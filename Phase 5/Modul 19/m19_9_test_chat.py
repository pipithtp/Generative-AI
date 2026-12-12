import pytest
import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from tests.test_chat import test_health, test_chat_missing_auth, test_chat_invalid_model

if __name__ == "__main__":
    print("=== 19.9 Running Automated Chat Tests ===")
    test_health()
    print("[PASS] test_health")
    test_chat_missing_auth()
    print("[PASS] test_chat_missing_auth (401)")
    test_chat_invalid_model()
    print("[PASS] test_chat_invalid_model (422)")
    print("Semua test 19.9 berhasil dijalankan!")
