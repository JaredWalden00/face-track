import sys


def _check_python_version():
    if sys.version_info < (3, 9):
        sys.stderr.write(
            f"face-track requires Python >= 3.9. Detected: {sys.version.split()[0]}\n"
        )
        sys.exit(1)


def main():
    _check_python_version()
    from gui import run
    run()


if __name__ == "__main__":
    main()
