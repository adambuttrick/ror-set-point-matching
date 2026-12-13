"""Check the strict training inputs without opening validation or test data."""
import argparse
import json
import os
import shutil
from pathlib import Path

from institution_folds import AUDIT_SHA, RECORDS_SHA, checked, training_inputs
from ror_set_point.common.io import sha256
from ror_set_point.inference.fast import verify_bundle


FIT_SHA = "f85868679394e8ff50574ef9e0453512a3d5b7088dcb8146bb4234ee31d9dd87"
LABELS_SHA = "be7db065187cdb7466a4cb0cddb26fc19757eec3976c3bd2f72386079db382a2"
CHECKSUMS_SHA = "b43588bfa36f2b62e3645e168a71ff9f89f5dbeb7a2429be309d34f26a7e02fe"

_DEFAULT = object()


def _verify_release():
    return os.environ.get("STRICT_VERIFY_RELEASE", "1") != "0"


def training_dir(model):
    """Resolve training artifacts from either /fast/training_data or a flat train.sh output folder."""
    model = Path(model)
    td = model / "training_data"
    return td if td.is_dir() else model


def foundation_dir(model, prefix):
    """Resolve a foundation model folder from either a packaged fast bundle or a training directory."""
    model = Path(model)
    for candidate in (model / prefix / "model", model / prefix, training_dir(model) / prefix / "model"):
        if (candidate / "config.json").is_file() or candidate.is_dir():
            if candidate == model / prefix and (model / prefix / "model").is_dir():
                continue
            return candidate
    return model / prefix


def prepare(model, records, held, output, *, step="replay", audit_path=None,
            expected_audit_sha=_DEFAULT, expected_records_sha=_DEFAULT, mode="unseen", fit_path=None):
    """Verify training files, model weights and set-model fold scores before fit or replay."""
    model, output = Path(model), Path(output)
    verify = _verify_release()
    if expected_audit_sha is _DEFAULT:
        expected_audit_sha = os.environ.get("AUDIT_SHA", AUDIT_SHA) if verify else None
    if expected_records_sha is _DEFAULT:
        expected_records_sha = os.environ.get("RECORDS_SHA", RECORDS_SHA) if verify else None

    training = training_dir(model)
    audit = Path(audit_path) if audit_path is not None else training / "fit/audit.json"
    manifest_path = model / "manifest.json"
    if manifest_path.is_file():
        verify_bundle(model, records, allow_new_records=(expected_records_sha is None))
        hashes = json.loads(manifest_path.read_text())["sha256"]
    else:
        if step != "fit" and fit_path is None:
            raise ValueError(f"missing {manifest_path} for step={step}")
        for prefix in ("retriever", "set_model"):
            if not ((model / prefix).is_dir() or (training / prefix / "model").is_dir()):
                raise ValueError(f"missing foundation {prefix} directory")
        hashes = None

    training_inputs(
        training, audit, held, records,
        audit_sha=expected_audit_sha,
        records_sha=expected_records_sha,
        require_strict=(mode == "unseen"),
    )
    report = json.loads(audit.read_text())
    for name, digest in report.get("foundation", {}).items():
        if "/model/" in name:
            rel = name.replace("/model/", "/")
            if hashes is not None and rel in hashes:
                if hashes[rel] != digest:
                    raise ValueError(f"{name} differs from the strict run")
            elif (model / rel).is_file():
                checked(model / rel, digest)
            elif (model / name).is_file():
                checked(model / name, digest)
            elif (training / name).is_file():
                checked(training / name, digest)
            else:
                raise ValueError(f"{name} missing from foundation model")
        elif (training / name).is_file():
            checked(training / name, digest)
        elif (model / name).is_file():
            checked(model / name, digest)
        else:
            raise ValueError(f"{name} missing from foundation model")
    for name, folder in (("retriever", "retriever_data"), ("set_model", "set_data")):
        sum_path = (training / name / "summary.json") if (training / name / "summary.json").is_file() else (model / name / "summary.json")
        summary = json.loads(sum_path.read_text())
        manifest = json.loads((training / folder / "manifest.json").read_text())
        if summary["data_sha256"] != manifest["sha256"]:
            raise ValueError(f"{name} was trained on different inputs")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(audit, output / "audit.json")


def check_labels(folder, *, expected_manifest_sha=_DEFAULT, expected_checksums_sha=_DEFAULT):
    """Verify the teacher scores, including row masks and candidate indices."""
    folder = Path(folder)
    verify = _verify_release()
    if expected_manifest_sha is _DEFAULT:
        expected_manifest_sha = os.environ.get("LABELS_SHA", LABELS_SHA) if verify else None
    if expected_checksums_sha is _DEFAULT:
        expected_checksums_sha = os.environ.get("CHECKSUMS_SHA", CHECKSUMS_SHA) if verify else None
    manifest = folder / "manifest.json"
    if expected_manifest_sha is not None:
        checked(manifest, expected_manifest_sha)
    elif not manifest.is_file():
        raise ValueError("missing teacher labels manifest.json")
    checksums_path = folder / "checksums.json"
    if expected_checksums_sha is not None:
        checked(checksums_path, expected_checksums_sha)
    elif not checksums_path.is_file():
        raise ValueError("missing teacher labels checksums.json")
    checksums = json.loads(checksums_path.read_text())
    for name, digest in checksums.items():
        checked(folder / name, digest)


def check_fit(model, fit=None, *, expected_fit_sha=_DEFAULT, expected_audit_sha=_DEFAULT,
              expected_human_rows=_DEFAULT):
    """Check the initial reviewer, its scorer and their shared training audit."""
    model = Path(model)
    verify = _verify_release()
    if expected_fit_sha is _DEFAULT:
        expected_fit_sha = os.environ.get("FIT_SHA", FIT_SHA) if verify else None
    if expected_audit_sha is _DEFAULT:
        expected_audit_sha = os.environ.get("AUDIT_SHA", AUDIT_SHA) if verify else None
    if expected_human_rows is _DEFAULT:
        expected_human_rows = int(os.environ.get("EXPECTED_HUMAN_ROWS", "16260")) if verify else None
    if fit is None:
        fit = training_dir(model) / "fit"
        if expected_fit_sha is not None:
            checked(fit / "fit.json", expected_fit_sha)
        scorer = model / "scorer.safetensors"
    else:
        fit = Path(fit)
        scorer = fit / "scorer.safetensors"
    audit_path = fit / "audit.json"
    if expected_audit_sha is not None:
        checked(audit_path, expected_audit_sha)
    audit_sha = sha256(audit_path)
    audit = json.loads(audit_path.read_text())
    report = json.loads((fit / "fit.json").read_text())
    strict = audit.get("strict", True)
    if (report["audit_sha256"] != audit_sha
            or (strict and report["teacher"].get("held_out") != audit["inputs"].get("held_out"))
            or report["teacher"]["stage1"] != audit["sha256"]["stage1.jsonl.gz"]
            or any(s["held_out_positives"] for s in report["stages"])
            or (expected_human_rows is not None and report["reviewer"]["human"]["rows"] != expected_human_rows)
            or report["reviewer"]["depth"] != 22):
        raise ValueError("incompatible training inputs or reviewer")
    return checked(scorer, report["scorer_sha256"]), checked(fit / "reviewer.safetensors", report["reviewer_sha256"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", default=os.environ.get("STEP", "replay"))
    ap.add_argument("--fast-root", type=Path, default=Path(os.environ.get("FAST_ROOT", "/fast")))
    ap.add_argument("--records", default=os.environ.get("RECORDS"))
    ap.add_argument("--held", default=os.environ.get("HELD"))
    ap.add_argument("--run", type=Path, default=Path(os.environ["RUN"]) if "RUN" in os.environ else None)
    ap.add_argument("--audit", type=Path, default=Path(os.environ["AUDIT"]) if os.environ.get("AUDIT") else None)
    ap.add_argument("--fit", type=Path, default=Path(os.environ["FIT"]) if os.environ.get("FIT") else None)
    ap.add_argument("--mode", choices=("unseen", "full"), default=os.environ.get("MODE", "unseen"))
    a = ap.parse_args(argv)
    if not a.records or a.run is None:
        raise SystemExit("RECORDS and RUN must be set")
    held = a.held if a.mode == "unseen" else None
    prepare(a.fast_root, a.records, held, a.run, step=a.step, audit_path=a.audit, mode=a.mode, fit_path=a.fit)


if __name__ == "__main__":
    main()
