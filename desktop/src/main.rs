//! Kani for desktop (macOS and Windows): a chat assistant that runs Kelus Corp.'s own models on this computer.
//! No account, no server: replies are generated locally from the same weights as kani.kelus.org.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod engine;
mod local;
mod models;
mod theme;
mod speech;
mod tokenizer;
mod voice;
mod whisper;

use std::io::Write;
use std::sync::atomic::AtomicBool;

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--ask") {
        std::process::exit(ask(&args, i));
    }
    if let Some(code) = voice::command(&args) {
        std::process::exit(code);
    }
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon-256.png"))
        .unwrap_or_default();
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Kani")
            .with_app_id("org.kelus.kani")
            .with_inner_size([1040.0, 720.0])
            .with_min_inner_size([640.0, 460.0])
            .with_fullsize_content_view(true)
            .with_titlebar_shown(false)
            .with_title_shown(false)
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native(
        "Kani",
        options,
        Box::new(|cc| Ok(Box::new(app::KaniApp::new(cc)))),
    )
}

/// `kani-desktop --ask "question" [--model otter-4-13] [--tokens 120]`: one greedy reply on the terminal, for tests.
fn ask(args: &[String], i: usize) -> i32 {
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|j| args.get(j + 1))
            .cloned()
    };
    let question = args.get(i + 1).cloned().unwrap_or_default();
    let id = flag("--model").unwrap_or_else(|| "otter-4-13".into());
    let tokens: usize = flag("--tokens").and_then(|t| t.parse().ok()).unwrap_or(120);
    let started = std::time::Instant::now();
    let model = match models::load(&id) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("{error}");
            return 1;
        }
    };
    eprintln!(
        "loaded {} in {:.1}s",
        model.name,
        started.elapsed().as_secs_f32()
    );
    let turns = vec![engine::Turn {
        role: engine::Role::User,
        content: question,
    }];
    if let Some(reply) = local::local_answer(&turns) {
        println!("{reply}");
        return 0;
    }
    let started = std::time::Instant::now();
    let settings = engine::Settings {
        max_tokens: tokens,
        temperature: 0.0,
        top_k: 30,
    };
    let result = model.generate(&turns, settings, &AtomicBool::new(false), |text| {
        print!("{text}");
        let _ = std::io::stdout().flush();
    });
    println!();
    match result {
        Ok(usage) => {
            let seconds = started.elapsed().as_secs_f32();
            eprintln!(
                "{} prompt + {} reply tokens in {seconds:.1}s ({:.1} tokens/s)",
                usage.input,
                usage.output,
                usage.output as f32 / seconds
            );
            0
        }
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}
