# Security Policy

OwnLens is a local-first application: the server binds to
`127.0.0.1` by default, nothing is uploaded, and there is no telemetry. LAN access
is opt-in (toggled in **Settings → General**) and stays behind a password. Because it indexes
private photos and videos, security reports are taken seriously, even though
the project is maintained by one person.

## Supported versions

Only the **latest release** (and the current `main` branch) receives security
fixes. If you are on an older release, please update before reporting, or check
that the problem still exists on the latest one.

## Reporting a vulnerability

**Please do not open a public issue, discussion or pull request for a
vulnerability.**

Use GitHub's private vulnerability reporting: open the repository's **Security**
tab, choose **Report a vulnerability**, and describe the problem.

A useful report includes:

- what is affected (version or commit, Windows version, normal mode or LAN mode);
- the steps to reproduce, ideally as a short script or request sequence;
- the impact you believe it has;
- a suggested fix, if you have one.

Please use **synthetic or placeholder media** in your proof of concept. Never
attach real photos or videos of other people, and never attach anything
involving minors.

## Scope

In scope:

- Authentication, password and session handling (Argon2id password hashing,
  signed session cookies, logout, the short allow-list of routes that are
  reachable without a session, and the login throttle described below),
  including any way to get around the throttle.
- Exposure in LAN mode: anything reachable without a valid session, or by a
  device that should not have access, or anything that makes `run.bat` listen
  on more than `127.0.0.1`.
- Path traversal or arbitrary file read/write through the media, thumbnail,
  file, folder-scanning, export or download endpoints (any way to read or
  overwrite files outside the folders the user added, or outside the project's
  `data/` folder).
- Model-download integrity: ONNX models that do not come through
  `huggingface_hub` are pinned by SHA-256 and verified before use; the offline
  model pack is verified before it is built and before every load. Bypasses of
  that verification, or a way to make the app execute an unverified model file,
  are in scope.
- Cross-site scripting or request forgery in the web UI, and unsafe handling of
  file names, tags, OCR text or other user-controlled strings that end up in the
  page.
- Command injection through launchers, `scripts/setup.ps1`, or ffmpeg
  invocations.

Out of scope:

- **Exposing the server to the internet** (port forwarding, a reverse proxy, a
  tunnel, a public cloud VM). This is explicitly unsupported; the README tells
  users not to do it. Findings that require such a setup will be closed, though
  documentation improvements are welcome.
- Vulnerabilities in third-party model weights themselves (for example a flaw in
  a model's behaviour or training data) or in upstream libraries; please report
  those upstream. If the project pins or ships a vulnerable library version,
  that *is* in scope.
- Attacks that need prior control of the user's machine or an already-logged-in
  browser session on it, or physical access to the computer.
- The accuracy of search, classification, nudity or age detection. These are
  quality issues, not vulnerabilities; report them as ordinary issues, without
  attaching the images in question.
- Denial of service by a user who already has a valid session (for example
  indexing a very large folder).

## Login brute-force protection

Failed logins on `/api/auth/login` are throttled in memory:

- Each client address gets 5 free failed attempts. After that it is locked for
  30 seconds, and every further failure doubles the lock, up to 15 minutes.
  While an address is locked the server answers `429 Too Many Requests` with a
  `Retry-After` header and does not check the password at all, so a guess made
  during a lock can never succeed.
- All non-loopback addresses together share a second ceiling with the same
  doubling after 20 failures, so switching addresses does not help. Requests
  that carry an `X-Forwarded-For` header (which the app never legitimately
  receives, since it is not meant to run behind a proxy) are all throttled as
  one address.
- Loopback (`127.0.0.1`) gets the same per-address limit, because a malicious
  web page using DNS rebinding, or any other program on the PC, also connects
  from loopback. It is not part of the shared ceiling, so an attack from the
  LAN cannot lock out someone sitting at the PC.
- Failures are forgotten after 24 hours, and a successful login clears the
  counter for its own address.
- Only failure timestamps per address are kept, in memory. Restarting the app
  clears them.

As a result, a device on the LAN can deliberately keep other LAN devices
locked out, for at most 15 minutes after its last failed attempt; logging in at
the PC itself keeps working. The throttle slows guessing down, but it does not
make a weak password safe, so use a long one in LAN mode.

## What to expect

This is a best-effort process run by one maintainer:

- I will try to acknowledge a report within about a week, but there is no
  guaranteed response time.
- I will confirm whether I can reproduce it, work on a fix, and tell you when a
  release containing it is out.
- Disclosure is coordinated: please give me a reasonable time to fix the problem
  before you publish details. If a fix takes long, I will say so and we can agree
  on a date.
- With your permission, you will be credited in the release notes or advisory.
  There is no bug bounty.
