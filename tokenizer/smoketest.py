import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent

test_dirs = sorted(
    path for path in ROOT_DIR.iterdir()
    if path.is_dir() and (path / "smoketest.py").exists()
)

if not test_dirs:
    print("No smoketest.py files found!")
    sys.exit(1)

print(f"Found {len(test_dirs)} tokenizer tests.")

results = []

for index, directory in enumerate(test_dirs, start=1):

    print("\n" + "=" * 70)
    print(f"[{index}/{len(test_dirs)}] Running: {directory.name}")
    print("=" * 70)

    try:
        process = subprocess.run(
            [sys.executable, "smoketest.py"],
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        if process.stdout:
            print(process.stdout)

        if process.stderr:
            print("--- STDERR ---")
            print(process.stderr)

        status = "SUCCESS" if process.returncode == 0 else "FAILED"

        results.append((directory.name, status))

    except Exception as error:
        print(f"Execution error: {error}")
        results.append((directory.name, "ERROR"))


print("\n\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

for name, status in results:
    print(f"{name:<35} {status}")

successful = sum(status == "SUCCESS" for _, status in results)
failed = len(results) - successful

print("-" * 70)
print(f"Total: {len(results)}")
print(f"Successful: {successful}")
print(f"Failed: {failed}")