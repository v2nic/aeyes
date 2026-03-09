use anyhow::{anyhow, bail, Context, Result};
use clap::{CommandFactory, Parser, Subcommand};
use image::RgbImage;
use nokhwa::{
    pixel_format::RgbFormat,
    query, native_api_backend, Buffer,
    threaded::CallbackCamera,
    utils::{ApiBackend, CameraInfo, RequestedFormat, RequestedFormatType},
};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::time::sleep;
use tracing::{info, warn, Level};

const SOCKET_PATH: &str = "/tmp/aeyes.sock";
const PID_PATH: &str = "/tmp/aeyes.pid";

#[derive(Parser)]
#[command(name = "aeyes", about = "AI Eyes - Fast webcam captures via daemon")]
struct Cli {
    #[arg(long, hide = true)]
    daemon: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    Start {
        #[arg(short, long)]
        camera: Option<String>,
    },
    Capture {
        #[arg(short, long, default_value = "/tmp/aeyes-last.jpg")]
        output: PathBuf,
        #[arg(short, long)]
        camera: Option<String>,
    },
    Stop,
    Status,
    List,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().with_max_level(Level::INFO).init();

    let cli = Cli::parse();
    if cli.daemon {
        run_daemon(env::var("AEYES_CAMERA").ok()).await?;
        return Ok(());
    }

    match cli.command {
        Some(Commands::Start { camera }) => start_daemon(camera).await?,
        Some(Commands::Capture { output, camera }) => capture(&output, camera).await?,
        Some(Commands::Stop) => stop_daemon().await?,
        Some(Commands::Status) => status().await?,
        Some(Commands::List) => list_cameras()?,
        None => {
            Cli::command().print_help()?;
            println!();
        }
    }
    Ok(())
}

async fn is_running() -> bool {
    UnixStream::connect(SOCKET_PATH).await.is_ok()
}

async fn start_daemon(camera: Option<String>) -> Result<()> {
    if is_running().await {
        println!("Daemon is already running.");
        return Ok(());
    }

    validate_camera_selection(camera.as_deref())?;

    let exe = env::current_exe()?;
    let mut cmd = tokio::process::Command::new(&exe);
    cmd.arg("--daemon")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(false);

    if let Some(camera) = camera.as_ref() {
        cmd.env("AEYES_CAMERA", camera);
    }

    let child = cmd.spawn()?;
    let pid = child.id().context("child process has no PID")?;
    std::fs::write(PID_PATH, pid.to_string().as_bytes())?;

    println!("Daemon started (PID: {pid})");
    sleep(Duration::from_secs(2)).await;
    Ok(())
}

async fn stop_daemon() -> Result<()> {
    if let Ok(pid_str) = std::fs::read_to_string(PID_PATH) {
        if let Ok(pid) = pid_str.trim().parse::<u32>() {
            let _ = tokio::process::Command::new("kill")
                .arg(pid.to_string())
                .status()
                .await;
        }
    }
    let _ = std::fs::remove_file(SOCKET_PATH);
    let _ = std::fs::remove_file(PID_PATH);
    println!("Daemon stopped.");
    Ok(())
}

async fn status() -> Result<()> {
    if is_running().await {
        println!("Daemon is running.");
    } else {
        println!("Daemon is not running.");
    }
    Ok(())
}

async fn capture(output: &Path, camera: Option<String>) -> Result<()> {
    if !is_running().await {
        start_daemon(camera).await?;
    }

    let mut attempts = 0;
    loop {
        attempts += 1;
        let mut stream = UnixStream::connect(SOCKET_PATH).await?;
        let cmd = format!("capture {}\n", output.to_string_lossy());
        stream.write_all(cmd.as_bytes()).await?;

        let mut buf = vec![0u8; 1024];
        let n = stream.read(&mut buf).await?;
        let response = String::from_utf8_lossy(&buf[..n]).trim().to_string();

        match response.as_str() {
            "OK" => {
                println!("Captured to {}", output.display());
                return Ok(());
            }
            "NOFRAME" if attempts < 20 => sleep(Duration::from_millis(500)).await,
            "NOFRAME" => bail!("daemon did not produce a frame in time"),
            other => bail!("daemon error: {other}"),
        }
    }
}

async fn run_daemon(camera_selector: Option<String>) -> Result<()> {
    let _ = std::fs::remove_file(SOCKET_PATH);

    let selected = resolve_camera(camera_selector.as_deref())?;
    let listener = UnixListener::bind(SOCKET_PATH)?;
    std::fs::write(PID_PATH, std::process::id().to_string().as_bytes())?;
    info!("Daemon running for camera {}", display_camera(&selected));

    let latest_frame: Arc<Mutex<Option<Buffer>>> = Arc::new(Mutex::new(None));
    let frame_sink = Arc::clone(&latest_frame);
    let requested = RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestResolution);
    let mut camera = CallbackCamera::new(selected.index().clone(), requested, move |frame| {
        if let Ok(mut slot) = frame_sink.lock() {
            *slot = Some(frame);
        }
    })?;
    camera.open_stream()?;
    info!("Camera stream opened and kept warm");

    loop {
        let (mut stream, _) = match listener.accept().await {
            Ok(p) => p,
            Err(e) => {
                warn!("Accept error: {e:?}");
                sleep(Duration::from_millis(100)).await;
                continue;
            }
        };

        let latest_frame = Arc::clone(&latest_frame);
        tokio::spawn(async move {
            let mut buf = vec![0u8; 4096];
            let n = match stream.read(&mut buf).await {
                Ok(n) => n,
                Err(_) => return,
            };
            let cmd = String::from_utf8_lossy(&buf[..n]);
            if let Some(path_str) = cmd.strip_prefix("capture ").and_then(|s| s.strip_suffix('\n')) {
                let path = PathBuf::from(path_str.trim());
                let frame = latest_frame.lock().ok().and_then(|slot| slot.clone());
                match frame {
                    Some(frame) => match save_frame(&frame, &path) {
                        Ok(_) => {
                            let _ = stream.write_all(b"OK").await;
                        }
                        Err(e) => {
                            let _ = stream.write_all(format!("ERROR: {e}").as_bytes()).await;
                        }
                    },
                    None => {
                        let _ = stream.write_all(b"NOFRAME").await;
                    }
                }
            } else {
                let _ = stream.write_all(b"ERROR: unknown command").await;
            }
            let _ = stream.shutdown().await;
        });
    }
}

fn save_frame(frame: &Buffer, path: &Path) -> Result<()> {
    let img: RgbImage = frame.decode_image::<RgbFormat>()?;
    img.save(path)
        .with_context(|| format!("failed to save to {}", path.display()))?;
    Ok(())
}

fn list_cameras() -> Result<()> {
    let cams = available_cameras()?;
    if cams.is_empty() {
        println!("No cameras found.");
        return Ok(());
    }
    for cam in cams {
        println!("id={}\tname={}\tdesc={}", stable_id(&cam), cam.human_name(), cam.description());
    }
    Ok(())
}

fn validate_camera_selection(selector: Option<&str>) -> Result<()> {
    let cams = available_cameras()?;
    if cams.is_empty() {
        bail!("no cameras found")
    }
    if selector.is_none() && cams.len() > 1 {
        println!("Multiple cameras found. Re-run with --camera <name-or-id>. Available cameras:");
        for cam in cams {
            println!("  {}\t{}", stable_id(&cam), cam.human_name());
        }
        bail!("camera selection required")
    }
    if let Some(s) = selector {
        let matches = find_matching_cameras(&cams, s);
        if matches.is_empty() {
            bail!("no camera matched '{s}'")
        }
        if matches.len() > 1 {
            println!("Camera selector '{s}' is ambiguous. Matches:");
            for cam in matches {
                println!("  {}\t{}", stable_id(cam), cam.human_name());
            }
            bail!("camera selection ambiguous")
        }
    }
    Ok(())
}

fn resolve_camera(selector: Option<&str>) -> Result<CameraInfo> {
    let cams = available_cameras()?;
    if cams.is_empty() {
        bail!("no cameras found")
    }
    match selector {
        Some(s) => {
            let matches = find_matching_cameras(&cams, s);
            if matches.len() == 1 {
                Ok(matches[0].clone())
            } else if matches.is_empty() {
                bail!("no camera matched '{s}'")
            } else {
                bail!("camera selector '{s}' is ambiguous")
            }
        }
        None if cams.len() == 1 => Ok(cams[0].clone()),
        None => bail!("multiple cameras found; use --camera <name-or-id>"),
    }
}

fn available_cameras() -> Result<Vec<CameraInfo>> {
    let backend = native_api_backend().unwrap_or(ApiBackend::Auto);
    query(backend).map_err(|e| anyhow!(e.to_string()))
}

fn find_matching_cameras<'a>(cams: &'a [CameraInfo], selector: &str) -> Vec<&'a CameraInfo> {
    let selector = selector.to_lowercase();
    cams.iter()
        .filter(|cam| {
            let name = cam.human_name().to_lowercase();
            let id = stable_id(cam).to_lowercase();
            name == selector || id == selector || name.contains(&selector) || id.contains(&selector)
        })
        .collect()
}

fn stable_id(cam: &CameraInfo) -> String {
    let misc = cam.misc();
    if !misc.trim().is_empty() {
        misc
    } else {
        cam.index().to_string()
    }
}

fn display_camera(cam: &CameraInfo) -> String {
    format!("{} ({})", cam.human_name(), stable_id(cam))
}
