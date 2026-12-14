from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from fastapi import Cookie, Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import ADMIN_PASSWORD, ADMIN_USERNAME, AUTH_SECRET_KEY, TOKEN_TTL_SECONDS
from app.database import get_db
from app.models import AdminUser, SystemSetting

COOKIE_NAME = "admin_token"
_PROCESS_SECRET = secrets.token_hex(32)


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt_bytes = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 120_000)
    return f"{salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        salt_hex, digest_hex = stored_hash.split("$", 1)
        salt_bytes = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 120_000).hex()
    return hmac.compare_digest(candidate, digest_hex)


def _get_signing_secret(db: Session) -> bytes:
    if AUTH_SECRET_KEY:
        return AUTH_SECRET_KEY.encode("utf-8")
    row = db.get(SystemSetting, "auth_secret")
    if row is None:
        row = SystemSetting(key="auth_secret", value=_PROCESS_SECRET)
        db.add(row)
        db.commit()
    return row.value.encode("utf-8")


def create_access_token(username: str, db: Session) -> str:
    """Create a signed, expiring HMAC-SHA256 bearer/cookie token."""
    payload = {"sub": username, "exp": int(time.time()) + TOKEN_TTL_SECONDS}
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=").decode("ascii")
    sig = hmac.new(_get_signing_secret(db), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def decode_access_token(token: str, db: Session) -> str | None:
    """Validate token signature and expiration, returning the admin username if valid."""
    try:
        payload_b64, sig = token.split(".", 1)
    except ValueError:
        return None
    expected_sig = hmac.new(_get_signing_secret(db), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return str(payload.get("sub")) if payload.get("sub") else None


def seed_default_admin(db: Session) -> AdminUser:
    """Ensure at least one admin account exists in the database."""
    existing = db.scalar(select(AdminUser).where(AdminUser.username == ADMIN_USERNAME))
    if existing:
        return existing
    admin = AdminUser(
        username=ADMIN_USERNAME,
        full_name="System Administrator",
        password_hash=hash_password(ADMIN_PASSWORD),
    )
    db.add(admin)
    db.commit()
    db.refresh(admin)
    return admin


def authenticate_admin(db: Session, username: str, password: str) -> AdminUser | None:
    """Verify admin credentials against the database."""
    seed_default_admin(db)
    user = db.scalar(select(AdminUser).where(AdminUser.username == username.strip()))
    if not user or not verify_password(password, user.password_hash):
        return None
    return user


def _extract_token(authorization: str | None, cookie_token: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return cookie_token


def get_optional_admin(
    authorization: str | None = Header(default=None),
    admin_token: str | None = Cookie(default=None),
    db: Session = Depends(get_db),
) -> AdminUser | None:
    """Return the authenticated AdminUser if present and valid, else None."""
    token = _extract_token(authorization, admin_token)
    if not token:
        return None
    username = decode_access_token(token, db)
    if not username:
        return None
    return db.scalar(select(AdminUser).where(AdminUser.username == username))


def get_current_admin(
    admin: AdminUser | None = Depends(get_optional_admin),
) -> AdminUser:
    """Require a valid authenticated AdminUser."""
    if admin is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return admin
