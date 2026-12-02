from pathlib import Path

def main() -> None:
    print("Visual SLAM project starter")
    print(f"Project root: {Path(__file__).resolve().parents[1]}")
    print("Next: configure dataset path and implement/test the RGB-D loader.")

if __name__ == "__main__":
    main()
