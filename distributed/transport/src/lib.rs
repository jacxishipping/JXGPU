use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand_core::{OsRng, RngCore};
use rcgen::{
    BasicConstraints, Certificate, CertificateParams, DistinguishedName, DnType,
    ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose, SanType,
};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
use rustls::server::WebPkiClientVerifier;
use rustls::{
    ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection, StreamOwned,
};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_dist_protocol::{
    decode_payload, encode_frame, SignedWorkerIdentity, WireMessage, MAX_FRAME_BYTES,
};

#[allow(deprecated)]
fn crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Self-contained cluster PKI bundle generating a Cluster CA, a Coordinator server certificate,
/// and signed Worker client certificates for genuine mutual TLS (mTLS) authentication.
pub struct ClusterPki {
    pub ca_cert_der: CertificateDer<'static>,
    ca_cert: Certificate,
    ca_key: KeyPair,
}

#[derive(Clone)]
pub struct NodeTlsCredentials {
    pub cert_der: CertificateDer<'static>,
    pub key_der: Vec<u8>,
    pub ca_cert_der: CertificateDer<'static>,
}

impl NodeTlsCredentials {
    /// Persists the CA cert, node cert, and PKCS#8 private key as PEM files for multi-host deployment.
    pub fn save_pem_files(
        &self,
        ca_path: &Path,
        cert_path: &Path,
        key_path: &Path,
    ) -> JxResult<()> {
        for p in [ca_path, cert_path, key_path] {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let ca_pem = pem::encode(&pem::Pem::new(
            "CERTIFICATE",
            self.ca_cert_der.as_ref().to_vec(),
        ));
        let cert_pem = pem::encode(&pem::Pem::new(
            "CERTIFICATE",
            self.cert_der.as_ref().to_vec(),
        ));
        let key_pem = pem::encode(&pem::Pem::new("PRIVATE KEY", self.key_der.clone()));
        std::fs::write(ca_path, ca_pem)?;
        std::fs::write(cert_path, cert_pem)?;
        std::fs::write(key_path, key_pem)?;
        set_private_file_permissions(key_path)?;
        Ok(())
    }

    /// Loads CA cert, node cert, and PKCS#8 private key from PEM files on disk.
    pub fn load_pem_files(ca_path: &Path, cert_path: &Path, key_path: &Path) -> JxResult<Self> {
        let parse_der = |path: &Path| -> JxResult<Vec<u8>> {
            let text = std::fs::read_to_string(path)?;
            let parsed = pem::parse(text).map_err(|e| {
                JxError::Config(format!("failed to parse PEM {}: {e}", path.display()))
            })?;
            Ok(parsed.into_contents())
        };
        Ok(Self {
            ca_cert_der: CertificateDer::from(parse_der(ca_path)?),
            cert_der: CertificateDer::from(parse_der(cert_path)?),
            key_der: parse_der(key_path)?,
        })
    }
}

impl ClusterPki {
    /// Generates an ephemeral or persisted Cluster Root CA.
    pub fn generate_cluster_ca(cluster_name: &str) -> JxResult<Self> {
        let mut params = CertificateParams::default();
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, format!("JX-VGPU-CA-{cluster_name}"));
        params.distinguished_name = dn;
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];

        let ca_key = KeyPair::generate()
            .map_err(|e| JxError::Device(format!("failed to generate CA keypair: {e}")))?;
        let ca_cert = params
            .self_signed(&ca_key)
            .map_err(|e| JxError::Device(format!("failed to self-sign CA cert: {e}")))?;
        let ca_cert_der = ca_cert.der().clone();

        Ok(Self {
            ca_cert_der,
            ca_cert,
            ca_key,
        })
    }

    /// Issues a CA-signed mTLS certificate for the Coordinator or a Worker node.
    pub fn issue_node_cert(
        &self,
        common_name: &str,
        dns_sans: &[&str],
        is_server: bool,
    ) -> JxResult<NodeTlsCredentials> {
        let mut params = CertificateParams::default();
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, common_name);
        params.distinguished_name = dn;
        params.is_ca = IsCa::NoCa;
        params.key_usages = vec![
            KeyUsagePurpose::DigitalSignature,
            KeyUsagePurpose::KeyEncipherment,
        ];
        params.extended_key_usages = if is_server {
            vec![
                ExtendedKeyUsagePurpose::ServerAuth,
                ExtendedKeyUsagePurpose::ClientAuth,
            ]
        } else {
            vec![ExtendedKeyUsagePurpose::ClientAuth]
        };

        for san in dns_sans {
            if let Ok(ip) = san.parse::<std::net::IpAddr>() {
                params.subject_alt_names.push(SanType::IpAddress(ip));
            } else if let Ok(ia5) = (*san).try_into() {
                params.subject_alt_names.push(SanType::DnsName(ia5));
            }
        }

        let node_key = KeyPair::generate()
            .map_err(|e| JxError::Device(format!("failed to generate node key: {e}")))?;
        let node_cert = params
            .signed_by(&node_key, &self.ca_cert, &self.ca_key)
            .map_err(|e| JxError::Device(format!("failed to sign node cert: {e}")))?;

        Ok(NodeTlsCredentials {
            cert_der: node_cert.der().clone(),
            key_der: node_key.serialize_der(),
            ca_cert_der: self.ca_cert_der.clone(),
        })
    }
}

/// Builds a `rustls::ServerConfig` enforcing **mutual TLS (mTLS)** — clients without a CA-signed
/// certificate are rejected at the TLS handshake before any protocol bytes are processed.
pub fn build_mtls_server_config(creds: &NodeTlsCredentials) -> JxResult<Arc<ServerConfig>> {
    let provider = crypto_provider();
    let mut roots = RootCertStore::empty();
    roots
        .add(creds.ca_cert_der.clone())
        .map_err(|e| JxError::Device(format!("failed to add CA to server root store: {e}")))?;

    let client_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&provider))
            .build()
            .map_err(|e| JxError::Device(format!("failed to build mTLS client verifier: {e}")))?;

    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(creds.key_der.clone()));
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| JxError::Device(format!("TLS protocol version config failed: {e}")))?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(vec![creds.cert_der.clone()], key)
        .map_err(|e| JxError::Device(format!("failed to build mTLS ServerConfig: {e}")))?;
    Ok(Arc::new(config))
}

/// Builds a `rustls::ClientConfig` verifying the Coordinator's CA-signed certificate and presenting
/// the Worker's CA-signed client certificate.
pub fn build_mtls_client_config(creds: &NodeTlsCredentials) -> JxResult<Arc<ClientConfig>> {
    let provider = crypto_provider();
    let mut roots = RootCertStore::empty();
    roots
        .add(creds.ca_cert_der.clone())
        .map_err(|e| JxError::Device(format!("failed to add CA to client root store: {e}")))?;

    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(creds.key_der.clone()));
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| JxError::Device(format!("TLS protocol version config failed: {e}")))?
        .with_root_certificates(roots)
        .with_client_auth_cert(vec![creds.cert_der.clone()], key)
        .map_err(|e| JxError::Device(format!("failed to build mTLS ClientConfig: {e}")))?;
    Ok(Arc::new(config))
}

/// Ed25519 cryptographic identity keypair for signing worker registration claims.
#[derive(Clone)]
pub struct WorkerIdentityKey {
    worker_id: String,
    signing_key: SigningKey,
}

impl WorkerIdentityKey {
    pub fn generate(worker_id: impl Into<String>) -> Self {
        let mut seed = [0u8; 32];
        OsRng.fill_bytes(&mut seed);
        let signing_key = SigningKey::from_bytes(&seed);
        Self {
            worker_id: worker_id.into(),
            signing_key,
        }
    }

    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    pub fn public_key_hex(&self) -> String {
        to_hex(self.signing_key.verifying_key().as_bytes())
    }

    /// Persists the worker's 32-byte Ed25519 secret seed as hex with `0600` permissions on Unix (JXV-H09).
    pub fn save_key_file(&self, path: &Path) -> JxResult<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, to_hex(&self.signing_key.to_bytes()))?;
        set_private_file_permissions(path)?;
        Ok(())
    }

    /// Loads a persisted worker Ed25519 identity key from `path`.
    pub fn load_key_file(worker_id: impl Into<String>, path: &Path) -> JxResult<Self> {
        let hex = std::fs::read_to_string(path)?;
        let raw = from_hex(hex.trim())?;
        let seed: [u8; 32] = raw.try_into().map_err(|_| {
            JxError::Config(format!(
                "invalid Ed25519 key seed length in {}",
                path.display()
            ))
        })?;
        Ok(Self {
            worker_id: worker_id.into(),
            signing_key: SigningKey::from_bytes(&seed),
        })
    }

    /// Produces a fresh timestamped + 128-bit random-nonce Ed25519 signature proving ownership
    /// of `worker_id` with cryptographic replay protection.
    pub fn sign_registration(&self) -> SignedWorkerIdentity {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut nonce = [0u8; 16];
        OsRng.fill_bytes(&mut nonce);
        let nonce_hex = to_hex(&nonce);
        let msg = format!("jxvgpu-register:{}:{ts}:{nonce_hex}", self.worker_id);
        let sig = self.signing_key.sign(msg.as_bytes());
        SignedWorkerIdentity {
            worker_id: self.worker_id.clone(),
            public_key_hex: self.public_key_hex(),
            timestamp_unix_secs: ts,
            nonce_hex,
            signature_hex: to_hex(&sig.to_bytes()),
        }
    }
}

/// Bounded nonce replay guard tracking recently verified registration nonces within the
/// freshness window (`ttl_secs`, default 300s) so captured registration handshakes cannot be replayed.
pub struct ReplayGuard {
    ttl_secs: u64,
    max_entries: usize,
    seen: HashMap<String, u64>,
    order: VecDeque<(String, u64)>,
}

impl Default for ReplayGuard {
    fn default() -> Self {
        Self::new(300, 16_384)
    }
}

impl ReplayGuard {
    pub fn new(ttl_secs: u64, max_entries: usize) -> Self {
        Self {
            ttl_secs: ttl_secs.max(1),
            max_entries: max_entries.max(16),
            seen: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Evicts expired nonces and enforces the replay cache size ceiling.
    fn prune(&mut self, now_secs: u64) {
        while let Some((_nonce, seen_at)) = self.order.front() {
            let expired = now_secs.saturating_sub(*seen_at) > self.ttl_secs;
            if expired || self.seen.len() >= self.max_entries {
                if let Some((n, _)) = self.order.pop_front() {
                    self.seen.remove(&n);
                }
            } else {
                break;
            }
        }
    }

    /// Checks whether `nonce_hex` has already been consumed within the replay window, and records it if fresh.
    pub fn check_and_record(&mut self, nonce_hex: &str) -> JxResult<()> {
        if nonce_hex.len() != 32 {
            return Err(JxError::InvalidArgument(
                "registration identity missing 128-bit replay nonce".into(),
            ));
        }
        let _ = from_hex(nonce_hex)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.prune(now);
        if self.seen.contains_key(nonce_hex) {
            return Err(JxError::Device(
                "replayed worker registration nonce rejected".into(),
            ));
        }
        self.seen.insert(nonce_hex.to_string(), now);
        self.order.push_back((nonce_hex.to_string(), now));
        Ok(())
    }
}

/// Verifies a `SignedWorkerIdentity` Ed25519 signature, 128-bit nonce presence, and timestamp freshness (within 300s).
pub fn verify_worker_identity(
    identity: &SignedWorkerIdentity,
    allowed_pubkeys_hex: Option<&[String]>,
) -> JxResult<()> {
    if let Some(allowlist) = allowed_pubkeys_hex {
        if !allowlist.iter().any(|k| k == &identity.public_key_hex) {
            return Err(JxError::Device(format!(
                "worker '{}' public key is not in coordinator allowlist",
                identity.worker_id
            )));
        }
    }

    if identity.nonce_hex.len() != 32 {
        return Err(JxError::InvalidArgument(format!(
            "worker '{}' registration missing valid 128-bit hex nonce",
            identity.worker_id
        )));
    }
    let _ = from_hex(&identity.nonce_hex)?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if now.abs_diff(identity.timestamp_unix_secs) > 300 {
        return Err(JxError::Device(format!(
            "worker '{}' identity signature timestamp expired",
            identity.worker_id
        )));
    }

    let pk_bytes = from_hex(&identity.public_key_hex)?;
    let pk_arr: [u8; 32] = pk_bytes
        .try_into()
        .map_err(|_| JxError::InvalidArgument("invalid Ed25519 public key length".into()))?;
    let verifying_key = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|e| JxError::InvalidArgument(format!("invalid Ed25519 public key: {e}")))?;

    let sig_bytes = from_hex(&identity.signature_hex)?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| JxError::InvalidArgument("invalid Ed25519 signature length".into()))?;
    let signature = Signature::from_bytes(&sig_arr);

    let msg = format!(
        "jxvgpu-register:{}:{}:{}",
        identity.worker_id, identity.timestamp_unix_secs, identity.nonce_hex
    );
    verifying_key
        .verify(msg.as_bytes(), &signature)
        .map_err(|e| {
            JxError::Device(format!(
                "Ed25519 signature verification failed for worker '{}': {e}",
                identity.worker_id
            ))
        })
}

/// Verifies `identity` cryptographically AND rejects any previously seen nonce via `replay_guard`.
pub fn verify_worker_identity_with_replay_guard(
    identity: &SignedWorkerIdentity,
    allowed_pubkeys_hex: Option<&[String]>,
    replay_guard: &mut ReplayGuard,
) -> JxResult<()> {
    verify_worker_identity(identity, allowed_pubkeys_hex)?;
    replay_guard.check_and_record(&identity.nonce_hex)
}

/// Opens a mutual-TLS client stream to `addr` (verifying `server_dns_name`).
pub fn connect_mtls(
    addr: &str,
    server_dns_name: &str,
    client_cfg: Arc<ClientConfig>,
) -> JxResult<StreamOwned<ClientConnection, TcpStream>> {
    let tcp = TcpStream::connect(addr)?;
    let _ = tcp.set_nodelay(true);
    let server_name = ServerName::try_from(server_dns_name.to_string())
        .map_err(|e| JxError::InvalidArgument(format!("invalid TLS server name: {e}")))?;
    let conn = ClientConnection::new(client_cfg, server_name)
        .map_err(|e| JxError::Device(format!("failed to create TLS client connection: {e}")))?;
    Ok(StreamOwned::new(conn, tcp))
}

/// Wraps an accepted `TcpStream` in a mutual-TLS server stream.
pub fn accept_mtls(
    tcp: TcpStream,
    server_cfg: Arc<ServerConfig>,
) -> JxResult<StreamOwned<ServerConnection, TcpStream>> {
    let _ = tcp.set_nodelay(true);
    let conn = ServerConnection::new(server_cfg)
        .map_err(|e| JxError::Device(format!("failed to create TLS server connection: {e}")))?;
    Ok(StreamOwned::new(conn, tcp))
}

/// Writes a length-prefixed `WireMessage` frame to any `Write` stream (including mTLS streams).
pub fn write_message<W: Write>(stream: &mut W, msg: &WireMessage) -> JxResult<()> {
    let frame = encode_frame(msg)?;
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

/// Reads a length-prefixed `WireMessage` frame from any `Read` stream.
pub fn read_message<R: Read>(stream: &mut R) -> JxResult<WireMessage> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(JxError::ResourceLimitExceeded(format!(
            "invalid incoming frame length {len} (max {MAX_FRAME_BYTES})"
        )));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    decode_payload(&payload)
}

fn set_private_file_permissions(path: &Path) -> JxResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn from_hex(hex: &str) -> JxResult<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(JxError::InvalidArgument("odd hex string length".into()));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().chunks_exact(2) {
        let pair = std::str::from_utf8(chunk)
            .map_err(|_| JxError::InvalidArgument("non-UTF8 hex".into()))?;
        let byte = u8::from_str_radix(pair, 16)
            .map_err(|_| JxError::InvalidArgument("invalid hex digit".into()))?;
        out.push(byte);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn ed25519_signed_identity_verifies_and_rejects_tampering() {
        let key = WorkerIdentityKey::generate("worker-alpha");
        let signed = key.sign_registration();
        verify_worker_identity(&signed, Some(&[key.public_key_hex()])).expect("valid signature");

        let mut tampered = signed.clone();
        tampered.worker_id = "worker-imposter".to_string();
        assert!(verify_worker_identity(&tampered, None).is_err());

        // Reject unlisted public key
        assert!(verify_worker_identity(&signed, Some(&["00".repeat(32)])).is_err());

        // Replay protection (R8.2): first use succeeds, exact replay is rejected, fresh registration succeeds
        let mut guard = ReplayGuard::default();
        verify_worker_identity_with_replay_guard(
            &signed,
            Some(&[key.public_key_hex()]),
            &mut guard,
        )
        .expect("first registration must succeed");
        let replay_err = verify_worker_identity_with_replay_guard(
            &signed,
            Some(&[key.public_key_hex()]),
            &mut guard,
        )
        .unwrap_err();
        assert!(
            replay_err.to_string().contains("replay"),
            "unexpected replay error: {replay_err}"
        );

        let mut tampered_nonce = signed.clone();
        tampered_nonce.nonce_hex = "ab".repeat(16);
        assert!(verify_worker_identity(&tampered_nonce, None).is_err());

        let fresh = key.sign_registration();
        assert_ne!(fresh.nonce_hex, signed.nonce_hex);
        verify_worker_identity_with_replay_guard(&fresh, Some(&[key.public_key_hex()]), &mut guard)
            .expect("fresh nonce registration must succeed");

        // Persisted Ed25519 key roundtrip (JXV-H09)
        let tmp_key =
            std::env::temp_dir().join(format!("jxvgpu_test_ed25519_{}.key", std::process::id()));
        key.save_key_file(&tmp_key).expect("save key");
        let reloaded =
            WorkerIdentityKey::load_key_file("worker-alpha", &tmp_key).expect("load key");
        assert_eq!(reloaded.public_key_hex(), key.public_key_hex());
        let _ = std::fs::remove_file(&tmp_key);

        // Reject malformed incoming frames (0-byte and oversized length prefix)
        let mut zero_len: &[u8] = &[0, 0, 0, 0];
        assert!(read_message(&mut zero_len).is_err());
        let mut huge_len: &[u8] = &[0xFF, 0xFF, 0xFF, 0xFF];
        assert!(read_message(&mut huge_len).is_err());
    }

    #[test]
    fn mtls_handshake_accepts_signed_worker_and_rejects_untrusted_ca() {
        let pki = ClusterPki::generate_cluster_ca("test-cluster").expect("CA");
        let server_creds = pki
            .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
            .expect("server cert");
        let client_creds = pki
            .issue_node_cert("worker-1", &["localhost"], false)
            .expect("client cert");

        let server_cfg = build_mtls_server_config(&server_creds).expect("server cfg");
        let client_cfg = build_mtls_client_config(&client_creds).expect("client cfg");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap().to_string();

        let srv_cfg_clone = Arc::clone(&server_cfg);
        let server_thread = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().expect("accept");
            let mut tls = accept_mtls(tcp, srv_cfg_clone).expect("accept_mtls");
            let req = read_message(&mut tls).expect("read req");
            assert!(matches!(req, WireMessage::ClusterStatusRequest));
            write_message(
                &mut tls,
                &WireMessage::RegisterAck {
                    accepted: true,
                    reason: "ok".into(),
                    heartbeat_interval_ms: 500,
                },
            )
            .expect("write ack");
        });

        let mut client = connect_mtls(&addr, "localhost", client_cfg).expect("connect_mtls");
        write_message(&mut client, &WireMessage::ClusterStatusRequest).expect("send");
        let resp = read_message(&mut client).expect("recv");
        assert!(matches!(
            resp,
            WireMessage::RegisterAck { accepted: true, .. }
        ));
        server_thread.join().expect("server thread");

        // Now verify a rogue CA client certificate is REJECTED by mTLS!
        let rogue_pki = ClusterPki::generate_cluster_ca("rogue").expect("rogue CA");
        let rogue_client = rogue_pki
            .issue_node_cert("rogue-worker", &["localhost"], false)
            .expect("rogue cert");
        let rogue_cfg = build_mtls_client_config(&rogue_client).expect("rogue cfg");

        let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind2");
        let addr2 = listener2.local_addr().unwrap().to_string();
        let srv_thread2 = std::thread::spawn(move || {
            let (tcp, _) = listener2.accept().expect("accept2");
            let mut tls = accept_mtls(tcp, server_cfg).expect("accept_mtls2");
            read_message(&mut tls).is_err()
        });
        let mut rogue_stream = connect_mtls(&addr2, "localhost", rogue_cfg).expect("tcp connect");
        let _ = write_message(&mut rogue_stream, &WireMessage::ClusterStatusRequest);
        let _ = read_message(&mut rogue_stream);
        assert!(
            srv_thread2.join().expect("srv2"),
            "mTLS server must reject untrusted client certificate"
        );
    }
}
