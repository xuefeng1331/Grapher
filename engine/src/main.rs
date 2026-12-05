//! Grapher: a graphing calculator in the browser. This program is the whole app: it serves the page (built
//! in), does all the math (on every core and the graphics card, with as many digits as the zoom needs), opens
//! the browser, and stops a few minutes after its last page is closed.
//! Usage: grapher [port] [--lan] [--no-browser] [path/to/index.html]
//!   --lan         also serve other devices on the network (a phone) and print the address to open there
//!   --no-browser  only start the server
//!   index.html    serve this file instead of the built-in page (for working on the page)
mod big;
mod draw;
mod gpu;
mod lang;
mod num;
mod vm;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

const PAGE: &[u8] = include_bytes!("../../index.html");
const TABLE_PY: &str = include_str!("../../table.py");
/// sympy for variation tables: pinned wheels, checked against their hashes and unpacked with Python's own
/// zipfile, so no pip or venv is needed (Ubuntu's Python comes without them)
const INSTALL_PY: &str = "
import compileall, hashlib, io, sys, urllib.request, warnings, zipfile
warnings.simplefilter('ignore')  # sympy's own tests warn on new Pythons
for url, sha in [
    ('https://files.pythonhosted.org/packages/a2/09/77d55d46fd61b4a135c444fc97158ef34a095e5681d0a6c10b75bf356191/sympy-1.14.0-py3-none-any.whl', 'e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5'),
    ('https://files.pythonhosted.org/packages/43/e3/7d92a15f894aa0c9c4b49b8ee9ac9850d6e63b03c9c32c0367a13ae62209/mpmath-1.3.0-py3-none-any.whl', 'a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c'),
]:
    data = urllib.request.urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit('download does not match its hash: ' + url)
    zipfile.ZipFile(io.BytesIO(data)).extractall(sys.argv[1])
compileall.compile_dir(sys.argv[1], quiet=1)  # so the first table starts as fast as the rest
";
const READY: &str = "sympy-1.14.0-ready";
/// the formula editor (MathLive, MIT, see lib/mathlive), served from inside the program so the app works offline
const MATHLIVE: &[(&str, &[u8])] = &[
    ("mathlive.min.js", include_bytes!("../../lib/mathlive/mathlive.min.js")),
    ("fonts/KaTeX_AMS-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_AMS-Regular.woff2")),
    ("fonts/KaTeX_Caligraphic-Bold.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Caligraphic-Bold.woff2")),
    ("fonts/KaTeX_Caligraphic-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Caligraphic-Regular.woff2")),
    ("fonts/KaTeX_Fraktur-Bold.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Fraktur-Bold.woff2")),
    ("fonts/KaTeX_Fraktur-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Fraktur-Regular.woff2")),
    ("fonts/KaTeX_Main-Bold.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Main-Bold.woff2")),
    ("fonts/KaTeX_Main-BoldItalic.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Main-BoldItalic.woff2")),
    ("fonts/KaTeX_Main-Italic.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Main-Italic.woff2")),
    ("fonts/KaTeX_Main-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Main-Regular.woff2")),
    ("fonts/KaTeX_Math-BoldItalic.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Math-BoldItalic.woff2")),
    ("fonts/KaTeX_Math-Italic.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Math-Italic.woff2")),
    ("fonts/KaTeX_SansSerif-Bold.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_SansSerif-Bold.woff2")),
    ("fonts/KaTeX_SansSerif-Italic.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_SansSerif-Italic.woff2")),
    ("fonts/KaTeX_SansSerif-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_SansSerif-Regular.woff2")),
    ("fonts/KaTeX_Script-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Script-Regular.woff2")),
    ("fonts/KaTeX_Size1-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Size1-Regular.woff2")),
    ("fonts/KaTeX_Size2-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Size2-Regular.woff2")),
    ("fonts/KaTeX_Size3-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Size3-Regular.woff2")),
    ("fonts/KaTeX_Size4-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Size4-Regular.woff2")),
    ("fonts/KaTeX_Typewriter-Regular.woff2", include_bytes!("../../lib/mathlive/fonts/KaTeX_Typewriter-Regular.woff2")),
];

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static LAST: AtomicU64 = AtomicU64::new(0); // when the last request came, in seconds after START; 0: none yet

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let lan = args.iter().any(|a| a == "--lan");
    let port: u16 = args.iter().find_map(|a| a.parse().ok()).unwrap_or(8765);
    let page = args.iter().find(|a| !a.starts_with("--") && a.parse::<u16>().is_err()).map(PathBuf::from);
    let host = if lan { "0.0.0.0" } else { "127.0.0.1" };
    let listener = match TcpListener::bind((host, port)) {
        Ok(l) => l,
        // opened again while it runs (a second click on the icon): show the one that's there
        Err(_) if !lan && is_grapher(port) => return open_browser(port),
        Err(_) => TcpListener::bind((host, 0)).expect("can't open a port"),
    };
    let port = listener.local_addr().unwrap().port();
    LazyLock::force(&START);
    println!("Grapher is running at http://localhost:{port}/");
    if lan {
        match lan_ip() {
            Some(ip) => println!("On a phone or tablet on the same Wi-Fi, open http://{ip}:{port}/"),
            None => println!("No network found for other devices."),
        }
        println!("Press Ctrl+C to stop.");
    } else {
        println!("It stops by itself a few minutes after you close its page.");
        std::thread::spawn(stop_when_unused);
    }
    std::io::stdout().flush().ok();
    if !args.iter().any(|a| a == "--no-browser") {
        open_browser(port);
    }
    std::thread::spawn(gpu::warm);
    // a few requests at a time is all one page needs; more is someone flooding the port (with --lan)
    static BUSY: AtomicUsize = AtomicUsize::new(0);
    for mut stream in listener.incoming().flatten() {
        if BUSY.load(Ordering::Relaxed) >= 64 {
            let _ = reply(&mut stream, "503 Service Unavailable", "text/plain", b"busy");
            continue;
        }
        BUSY.fetch_add(1, Ordering::Relaxed);
        let page = page.clone();
        // big stack: formulas are walked recursively (lang.rs caps their length)
        let spawned = std::thread::Builder::new().stack_size(32 << 20).spawn(move || {
            let _ = handle(stream, page.as_deref());
            BUSY.fetch_sub(1, Ordering::Relaxed);
        });
        if spawned.is_err() {
            BUSY.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// open pages ask every 30 s; browsers slow the timers of hidden tabs to once a minute, hence 3 minutes
fn stop_when_unused() {
    loop {
        std::thread::sleep(Duration::from_secs(20));
        let last = LAST.load(Ordering::Relaxed);
        if last > 0 && START.elapsed().as_secs() > last + 180 {
            std::process::exit(0);
        }
    }
}

fn is_grapher(port: u16) -> bool {
    let ask = || -> std::io::Result<String> {
        let mut s = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(1))?;
        s.set_read_timeout(Some(Duration::from_secs(2)))?;
        s.write_all(b"GET /api/ping HTTP/1.0\r\n\r\n")?;
        let mut out = String::new();
        s.take(4096).read_to_string(&mut out)?;
        Ok(out)
    };
    ask().is_ok_and(|r| r.ends_with("\r\n\r\ngrapher"))
}

fn open_browser(port: u16) {
    let url = format!("http://localhost:{port}/");
    #[cfg(windows)]
    let opened = Command::new("cmd").args(["/C", "start", "", &url]).spawn();
    #[cfg(not(windows))]
    let opened = Command::new("xdg-open").arg(&url).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    if opened.is_err() {
        println!("Open {url} in your browser.");
    }
}

fn lan_ip() -> Option<std::net::IpAddr> {
    let s = UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("10.255.255.255:1").ok()?; // no packet is sent; this only picks the outgoing interface
    s.local_addr().ok().map(|a| a.ip())
}

fn handle(mut s: TcpStream, page: Option<&Path>) -> std::io::Result<()> {
    LAST.store(START.elapsed().as_secs().max(1), Ordering::Relaxed);
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    // the request line and headers get 16 KB in all: a line that never ends can't eat memory
    let mut r = BufReader::new(s.try_clone()?.take(16 << 10));
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or("").to_string();
    let path = words.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if len > 1 << 20 {
        return reply(&mut s, "413 Payload Too Large", "text/plain", b"too big");
    }
    let buffered = r.buffer().len(); // part of the body may already sit in the buffer
    r.get_mut().set_limit(len.saturating_sub(buffered) as u64);
    let mut body = vec![0; len];
    r.read_exact(&mut body)?;
    match (method.as_str(), path.as_str()) {
        ("GET", "/" | "/index.html") => match page.map(std::fs::read) {
            None => reply(&mut s, "200 OK", "text/html; charset=utf-8", PAGE),
            Some(Ok(b)) => reply(&mut s, "200 OK", "text/html; charset=utf-8", &b),
            Some(Err(_)) => reply(&mut s, "404 Not Found", "text/plain", b"index.html not found"),
        },
        ("GET", p) if p.starts_with("/lib/mathlive/") => match MATHLIVE.iter().find(|(name, _)| p[14..] == **name) {
            Some((name, b)) => reply(&mut s, "200 OK", if name.ends_with(".js") { "text/javascript; charset=utf-8" } else { "font/woff2" }, b),
            None => reply(&mut s, "404 Not Found", "text/plain", b"not found"),
        },
        ("GET" | "POST", "/api/ping") => reply(&mut s, "200 OK", "text/plain", b"grapher"),
        ("POST", "/api/render") => match draw::render(&String::from_utf8_lossy(&body)) {
            Ok(b) => reply(&mut s, "200 OK", "application/octet-stream", &b),
            Err(e) => reply(&mut s, "400 Bad Request", "text/plain", e.as_bytes()),
        },
        ("POST", "/api/table") => match table(&String::from_utf8_lossy(&body)) {
            Ok(b) => reply(&mut s, "200 OK", "application/json", &b),
            Err(e) => reply(&mut s, "400 Bad Request", "text/plain", e.as_bytes()),
        },
        _ => reply(&mut s, "404 Not Found", "text/plain", b"not found"),
    }
}

/// request: "row xmin xmax" then the rows as for /api/render. The row's formula goes to sympy as exact text
/// (table.py, run by the PC's Python); its JSON answer comes back unchanged.
fn table(body: &str) -> Result<Vec<u8>, String> {
    static RUNNING: AtomicUsize = AtomicUsize::new(0);
    let mut lines = body.split('\n');
    let head: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
    let (Some(row), Some(xmin), Some(xmax)) = (head.first().and_then(|v| v.parse::<usize>().ok()), head.get(1).and_then(|v| v.parse::<f64>().ok()), head.get(2).and_then(|v| v.parse::<f64>().ok())) else {
        return Err("bad header".into());
    };
    let texts: Vec<&str> = lines.take(500).map(|l| l.get(1..).unwrap_or("").split('\t').next().unwrap_or("")).collect();
    let f = lang::sympy_text(&texts, row)?;
    if !(xmin.is_finite() && xmax.is_finite() && xmin < xmax) {
        return Err("bad x range".into());
    }
    if RUNNING.fetch_add(1, Ordering::Relaxed) >= 2 {
        RUNNING.fetch_sub(1, Ordering::Relaxed);
        return Err("busy with another table".into());
    }
    let out = sympy(&format!("{{\"f\":{},\"xmin\":{xmin:?},\"xmax\":{xmax:?}}}", draw::text(&f)));
    RUNNING.fetch_sub(1, Ordering::Relaxed);
    out
}

fn sympy(req: &str) -> Result<Vec<u8>, String> {
    let Some(py) = python() else { return Ok(br#"{"error":"nopython"}"#.to_vec()) };
    let dir = data_dir();
    let lib = dir.join("lib");
    {
        static ONE: Mutex<()> = Mutex::new(()); // one install at a time
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        if !lib.join(READY).exists() {
            eprintln!("Downloading sympy for variation tables (first time only)…");
            let done = run(Command::new(&py).arg("-c").arg(INSTALL_PY).arg(&lib), b"", 600);
            if !matches!(done, Ok((true, _))) || std::fs::write(lib.join(READY), "").is_err() {
                return Ok(br#"{"error":"install"}"#.to_vec());
            }
        }
        let script = dir.join("table.py");
        if std::fs::read_to_string(&script).ok().as_deref() != Some(TABLE_PY) {
            std::fs::write(&script, TABLE_PY).map_err(|e| format!("can't write {}: {e}", script.display()))?;
        }
    }
    match run(Command::new(&py).arg(dir.join("table.py")).env("PYTHONPATH", &lib), req.as_bytes(), 20) {
        Err(e) if e == "timeout" => Ok(br#"{"error":"timeout"}"#.to_vec()),
        Err(e) => Err(e),
        Ok((_, out)) if out.is_empty() => Err("the table helper crashed".into()),
        Ok((_, out)) => Ok(out),
    }
}

/// the PC's own Python 3.9+ (sympy 1.14 needs it), as the full path of the interpreter. On Windows the `py`
/// launcher goes first: `python` there may be the Microsoft Store's stand-in.
fn python() -> Option<PathBuf> {
    let tries: &[&[&str]] = if cfg!(windows) { &[&["py", "-3"], &["python"], &["python3"]] } else { &[&["python3"], &["python"]] };
    tries.iter().find_map(|c| {
        let out = Command::new(c[0]).args(&c[1..]).args(["-c", "import sys; sys.version_info >= (3, 9) and print(sys.executable)"]).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
        let path = String::from_utf8(out.stdout).ok()?.trim().to_string();
        (!path.is_empty()).then(|| PathBuf::from(path))
    })
}

/// where sympy and table.py go: %LOCALAPPDATA%\Grapher, or ~/.local/share/grapher
fn data_dir() -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
    };
    base.unwrap_or_else(std::env::temp_dir).join(if cfg!(windows) { "Grapher" } else { "grapher" })
}

/// run a helper with `input` on stdin: (exited fine, its stdout), or Err("timeout") after `limit` seconds
fn run(cmd: &mut Command, input: &[u8], limit: u64) -> Result<(bool, Vec<u8>), String> {
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(|e| format!("can't start python: {e}"))?;
    child.stdin.take().unwrap().write_all(input).map_err(|e| e.to_string())?; // closed when dropped here
    let mut stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut out = vec![];
        let _ = stdout.by_ref().take(1 << 20).read_to_end(&mut out);
        out
    });
    let t0 = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| e.to_string())? {
            break s;
        }
        if t0.elapsed().as_secs() >= limit {
            let _ = child.kill();
            let _ = child.wait();
            return Err("timeout".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Ok((status.success(), reader.join().unwrap_or_default()))
}

fn reply(s: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    write!(s, "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len())?;
    s.write_all(body)
}
