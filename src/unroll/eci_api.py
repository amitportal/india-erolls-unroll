"""ECI Voter Portal (voters.eci.gov.in) public API payload builders.

Supports:
1. Encrypted part-list queries (`get-publish-part-list`) using the portal's RSA-OAEP + AES-256-GCM
   envelope (no login or CAPTCHA required).
2. Direct fixed-path public ECI roll downloads (`voters.eci.gov.in/eroll/...`) for EROLLGEN rolls
   (SIR 2026 / SSR 2027) that the portal serves publicly without CAPTCHA.
3. Request builders for historical CAPTCHA-gated rolls where a human operator enters the challenge
   interactively (this package does NOT include any automated CAPTCHA solver or bypass).
"""

import base64
import json
import os
from pathlib import Path
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

GW = "https://gateway-voters.eci.gov.in/"
SITE = "https://voters.eci.gov.in"
VPD = "https://gateway-vpd.eci.gov.in/"
MISKEY = "EROLLA32DVI09AJH"
_PUB = serialization.load_der_public_key(
    base64.b64decode(Path(__file__).with_name("eci_rsa_pub_b64.txt").read_text(encoding="ascii").strip())
)
_CAPTCHA_KEY = base64.b64decode("e855n97lc4tcPkj7WWsi38yNWpalLBLZzQdkqHWYbZ0=")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": SITE,
    "Referer": SITE + "/",
    "applicationname": "VSP",
    "channelidobo": "VSP",
    "platform-type": "ECIWEB",
}

EROLL = {
    "2026-sir-draft": {"year": 2026, "ref": "SIR-DraftRoll", "gen": "EROLLGEN", "rev": 1},
    "2026-sir-final": {"year": 2026, "ref": "SIR-FinalRoll", "gen": "EROLLGEN", "rev": 1},
    "2027-ssr-draft": {"year": 2027, "ref": "SSR-DraftRoll", "gen": "EROLLGEN", "rev": 1},
}


def enc_body(obj):
    key, iv = os.urandom(32), os.urandom(12)
    ct = AESGCM(key).encrypt(iv, json.dumps(obj, separators=(",", ":")).encode("utf-8"), None)
    wrapped = _PUB.encrypt(
        key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    )
    b64 = lambda data: base64.b64encode(data).decode("ascii")  # noqa: E731
    return {"encryptedPayload": b64(ct), "encryptedKey": b64(wrapped), "iv": b64(iv)}


def part_list_request(roll, ac, state="S24"):
    entry = EROLL[roll] if isinstance(roll, str) else roll
    body = {
        "stateCd": state,
        "acNumber": str(ac),
        "rollTypeRefId": entry["ref"],
        "pdfGenType": entry["gen"],
        "revisionNo": entry["rev"],
        "year": str(entry["year"]),
        "misKey": MISKEY,
    }
    return GW + "api/v1/printing-publish/get-publish-part-list", enc_body(body)


def roll_pdf_name(roll, state, ac, part, lang="HIN"):
    entry = EROLL[roll] if isinstance(roll, str) else roll
    return f"{entry['year']}-{entry['gen']}-{state}-{ac}-{entry['ref']}-Revision{entry['rev']}-{lang}-{part}-WI.pdf"


def roll_pdf_url(roll, state, ac, part, lang="HIN"):
    entry = EROLL[roll] if isinstance(roll, str) else roll
    return f"{SITE}/eroll/{entry['year']}/{state.lower()}/{entry['ref'].lower()}/{ac}/{roll_pdf_name(entry, state, ac, part, lang)}"


def is_pdf(data):
    return data[:5] == b"%PDF-" and data.rstrip()[-5:] == b"%%EOF"


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def captcha_url():
    return GW + "api/v1/captcha-service/getCaptcha/EROLL"


def captcha_decode(data_b64):
    raw = base64.b64decode(data_b64)
    decoded = json.loads(AESGCM(_CAPTCHA_KEY).decrypt(raw[:12], raw[12:], None))
    return decoded["id"], base64.b64decode(decoded["captcha"])


def roll_generate_request(published_roll_id, state, ac, district, parts, answer, captcha_id, lang="HIN"):
    body = {
        "stateCd": state,
        "acNumber": str(ac),
        "partNumberList": list(parts),
        "districtCd": district,
        "captcha": answer,
        "captchaId": captcha_id,
        "langCd": lang,
        "publishedRollId": published_roll_id,
        "misKey": MISKEY,
    }
    return GW + "api/v1/printing-publish/generate-published-pdfs", enc_body(body)


def file_url(file_id):
    return VPD + f"api/v1/ext-printing-publish/get-published-file?fileId={file_id}"
