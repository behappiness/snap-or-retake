import argparse
import subprocess
import sys

from check_submission import check

parser = argparse.ArgumentParser(description="Validate and upload a prediction CSV to Snap or Retake.")
parser.add_argument("submission", help="CSV produced by python -m src.predict")
parser.add_argument("--message", required=True, help="experiment change and out-of-fold RMSE")
parser.add_argument("--dry-run", action="store_true", help="validate without uploading")
args = parser.parse_args()
problems = check(args.submission, "data/raw/sample_submission.csv")
if problems:
    raise SystemExit("\n".join(problems))
print(f"{args.submission}: OK to upload", flush=True)
if not args.dry_run:
    subprocess.run([sys.executable, "-m", "kaggle", "competitions", "submit", "snap-or-retake",
                    "-f", args.submission, "-m", args.message, "--wait", "120"], check=True)
