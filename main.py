
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run_script(script, *args):
    print(f"\nRunning {script}...")
    subprocess.run(
        [sys.executable, str(ROOT / script), *args],
        cwd=ROOT,
        check=True
    )

def main():
    print("===== DEEPFAKE DETECTION =====")
    print("1. Prepare dataset")
    print("2. Train model")
    print("3. Exit")

    choice = input("Choose option: ")

    if choice == "1":
        run_script("dataset_prep.py")

    elif choice == "2":
        if not (ROOT / "results" / "split_manifest.csv").exists():
            print("Please prepare the dataset first.")
            return

        run_script(
            "train_eval.py",
            "--models", "convnext_fft",
            "--seeds", "42",
            "--epochs", "2",
            "--batch-size", "2"
        )

    elif choice == "3":
        print("Exiting...")

    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()
