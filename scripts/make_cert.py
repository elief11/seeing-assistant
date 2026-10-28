"""Create a self-signed HTTPS certificate for the server.

Why: a phone browser only allows camera and microphone access on HTTPS pages
(or on localhost). The phone reaches the laptop through its Wi-Fi address,
so the server must speak HTTPS. A self-signed certificate is enough for a demo:
the phone shows a warning once, and you accept it.

Run from the project folder:  python scripts/make_cert.py
Run it again whenever your laptop's Wi-Fi address changes.
"""
import datetime
import ipaddress
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

CERT_DIR = Path(__file__).resolve().parents[1] / "certs"


def local_ips():
    """IPv4 addresses of this computer (Wi-Fi, Ethernet, ...)."""
    ips = {"127.0.0.1"}
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        ips.add(info[4][0])
    # The address used to reach the internet is usually the Wi-Fi one.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(ips)


def main():
    CERT_DIR.mkdir(exist_ok=True)
    ips = local_ips()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Seeing Assistant (dev)")])
    now = datetime.datetime.now(datetime.timezone.utc)
    alt_names = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .sign(key, hashes.SHA256())
    )
    (CERT_DIR / "key.pem").write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ))
    (CERT_DIR / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print("Certificate created in", CERT_DIR)
    print("Valid for:", ", ".join(["localhost"] + ips))
    print("On your phone, open one of:")
    for ip in ips:
        if ip != "127.0.0.1":
            print(f"   https://{ip}:8000/mobile/")


if __name__ == "__main__":
    main()
