"""Check the strict training inputs without opening validation or test data."""
import json
import os
import shutil
from pathlib import Path

from institution_folds import AUDIT_SHA, checked, training_inputs
from ror_set_point.inference.fast import verify_bundle


FIT_SHA = "f85868679394e8ff50574ef9e0453512a3d5b7088dcb8146bb4234ee31d9dd87"
LABELS_SHA = "be7db065187cdb7466a4cb0cddb26fc19757eec3976c3bd2f72386079db382a2"
CHECKSUMS_SHA = "b43588bfa36f2b62e3645e168a71ff9f89f5dbeb7a2429be309d34f26a7e02fe"


def prepare(model, records, held, output):
    """The published audit covers three training files, the model weights and the set model's fold scores."""
    verify_bundle(model, records)
    training = model / "training_data"
    audit = training / "fit/audit.json"
    training_inputs(training, audit, held, records)
    report = json.loads(audit.read_text())
    hashes = json.loads((model / "manifest.json").read_text())["sha256"]
    for name, digest in report["foundation"].items():
        # verify_bundle has already checked the two model folders against the release manifest.
        if "/model/" in name:
            if hashes[name.replace("/model/", "/")] != digest:
                raise ValueError(f"{name} differs from the strict run")
        else:
            checked(training / name, digest)
    for name, folder in (("retriever", "retriever_data"), ("set_model", "set_data")):
        summary = json.loads((training / name / "summary.json").read_text())
        manifest = json.loads((training / folder / "manifest.json").read_text())
        if summary["data_sha256"] != manifest["sha256"]:
            raise ValueError(f"{name} was trained on different inputs")
    shutil.copyfile(audit, output / "audit.json")


def check_labels(folder):
    """Verify the released teacher scores, including row masks and candidate indices."""
    checked(folder / "manifest.json", LABELS_SHA)
    checksums = json.loads(checked(folder / "checksums.json", CHECKSUMS_SHA).read_text())
    for name, digest in checksums.items():
        checked(folder / name, digest)


def check_fit(model, fit=None):
    """Check the initial reviewer, its scorer and their shared training audit."""
    if fit is None:
        fit = model / "training_data/fit"
        checked(fit / "fit.json", FIT_SHA)
        scorer = model / "scorer.safetensors"
    else:
        scorer = fit / "scorer.safetensors"
    audit = json.loads(checked(fit / "audit.json", AUDIT_SHA).read_text())
    report = json.loads((fit / "fit.json").read_text())
    if (report["audit_sha256"] != AUDIT_SHA or report["teacher"]["held_out"] != audit["inputs"]["held_out"]
            or report["teacher"]["stage1"] != audit["sha256"]["stage1.jsonl.gz"]
            or any(s["held_out_positives"] for s in report["stages"])
            or report["reviewer"]["human"]["rows"] != 16260 or report["reviewer"]["depth"] != 22):
        raise ValueError("incompatible training inputs or reviewer")
    return checked(scorer, report["scorer_sha256"]), checked(fit / "reviewer.safetensors", report["reviewer_sha256"])


if __name__ == "__main__":
    prepare(Path("/fast"), os.environ["RECORDS"], os.environ["HELD"], Path(os.environ["RUN"]))
