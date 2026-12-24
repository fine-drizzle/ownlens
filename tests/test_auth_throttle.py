"""登入的暴力破解節流(app/auth.py 的 LoginThrottle、/api/auth/login 的 429)。"""

import pytest
from fastapi.testclient import TestClient

import app.auth as auth
import app.main as main

PASSWORD = "right-pass"


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(app_db, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(auth, "login_throttle", auth.LoginThrottle(clock=clock))
    auth.set_password(PASSWORD)
    return clock


def client_from(ip: str) -> TestClient:
    return TestClient(main.app, client=(ip, 50000))


def login(client: TestClient, password: str, **kwargs):
    return client.post("/api/auth/login", json={"password": password}, **kwargs)


def fail(client: TestClient, times: int) -> None:
    for _ in range(times):
        assert login(client, "wrong").status_code == 401


def test_throttle_kicks_in_after_free_failures_with_retry_after(clock):
    phone = client_from("192.168.1.20")
    fail(phone, auth.LOGIN_FREE_FAILURES)

    r = login(phone, "wrong")
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "30"
    assert r.json()["detail"] == "密碼錯誤次數太多,請 30 秒後再試"
    # 鎖住時連對的密碼都不看,否則鎖住的人照樣能知道哪次猜中。
    r = login(phone, PASSWORD)
    assert r.status_code == 429 and "lis_session" not in r.cookies

    clock.now += 10
    assert login(phone, "wrong").headers["Retry-After"] == "20"  # 被擋的那次不延長
    clock.now += 20
    assert login(phone, PASSWORD).status_code == 200


def test_lock_doubles_up_to_the_cap(clock):
    phone = client_from("192.168.1.20")
    fail(phone, auth.LOGIN_FREE_FAILURES)
    waits = []
    for _ in range(7):
        wait = int(login(phone, "wrong").headers["Retry-After"])
        waits.append(wait)
        clock.now += wait
        assert login(phone, "wrong").status_code == 401
    assert waits == [30, 60, 120, 240, 480, 900, 900]

    r = login(phone, "wrong")
    assert r.json()["detail"] == "密碼錯誤次數太多,請 15 分鐘後再試"


def test_success_resets_the_counter_for_that_address(clock):
    phone = client_from("192.168.1.20")
    fail(phone, auth.LOGIN_FREE_FAILURES - 1)
    assert login(phone, PASSWORD).status_code == 200

    fail(phone, auth.LOGIN_FREE_FAILURES)
    assert login(phone, "wrong").status_code == 429


def test_other_addresses_are_unaffected(clock):
    attacker = client_from("192.168.1.66")
    fail(attacker, auth.LOGIN_FREE_FAILURES)
    assert login(attacker, PASSWORD).status_code == 429

    phone = client_from("192.168.1.20")
    assert login(phone, "wrong").status_code == 401
    assert login(phone, PASSWORD).status_code == 200
    assert login(attacker, PASSWORD).status_code == 429


def test_failures_are_forgotten_after_the_window(clock):
    phone = client_from("192.168.1.20")
    fail(phone, auth.LOGIN_FREE_FAILURES)
    assert login(phone, "wrong").status_code == 429

    clock.now += auth.LOGIN_FAILURE_WINDOW_SECONDS + 1
    fail(phone, auth.LOGIN_FREE_FAILURES)
    assert login(phone, "wrong").status_code == 429


def test_shared_ceiling_stops_cycling_through_addresses(clock):
    per_address = auth.LOGIN_FREE_FAILURES - 1  # 每個位址都停在自己的上限之前
    hosts = auth.LOGIN_SHARED_FREE_FAILURES // per_address
    for i in range(hosts):
        fail(client_from(f"10.0.0.{i + 1}"), per_address)

    r = login(client_from("10.0.0.200"), PASSWORD)  # 從沒失敗過的新位址也一樣
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "30"
    # 在電腦前的本人(loopback)不受區網攻擊連累。
    assert login(client_from("127.0.0.1"), PASSWORD).status_code == 200


def test_successful_logins_do_not_count_toward_the_shared_ceiling(clock):
    for i in range(auth.LOGIN_SHARED_FREE_FAILURES + 5):
        assert login(client_from(f"10.0.1.{i + 1}"), PASSWORD).status_code == 200


def test_loopback_follows_the_same_per_address_rule(clock):
    local = client_from("127.0.0.1")
    fail(local, auth.LOGIN_FREE_FAILURES)
    r = login(local, PASSWORD)
    assert r.status_code == 429 and r.headers["Retry-After"] == "30"


def test_forwarded_header_cannot_name_a_fresh_address(clock):
    # uvicorn 會用 127.0.0.1 送來的 X-Forwarded-For 改寫 request.client。
    local = client_from("127.0.0.1")
    for i in range(auth.LOGIN_FREE_FAILURES):
        r = login(local, "wrong", headers={"X-Forwarded-For": f"10.9.9.{i + 1}"})
        assert r.status_code == 401
    r = login(local, PASSWORD, headers={"X-Forwarded-For": "10.9.9.99"})
    assert r.status_code == 429
    assert login(local, PASSWORD).status_code == 200  # 真正的 loopback 是另一格


def test_throttled_message_follows_request_language(clock):
    phone = client_from("192.168.1.20")
    fail(phone, auth.LOGIN_FREE_FAILURES)
    r = login(phone, "wrong", headers={"Accept-Language": "en"})
    assert r.status_code == 429
    assert r.json()["detail"] == "Too many wrong passwords. Try again in 30 seconds"


def test_parallel_attempts_are_booked_before_the_verdict():
    """還沒驗完的嘗試先算失敗,同時送一大批也只有免費的那幾次會被驗。"""
    throttle = auth.LoginThrottle(clock=FakeClock())
    for _ in range(auth.LOGIN_FREE_FAILURES):
        throttle.begin("192.168.1.20")
    with pytest.raises(auth.LoginThrottled):
        throttle.begin("192.168.1.20")
