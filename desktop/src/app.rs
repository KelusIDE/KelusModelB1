//! The window: chats on the left, the conversation in the middle, a message box at the bottom. Models load and
//! reply on background threads so the window never freezes.
use crate::engine::{Model, Role, Settings, Turn};
use crate::{local, models, theme, voice};
use eframe::egui::{self, Color32, RichText};
use egui_commonmark::{CommonMarkCache, CommonMarkViewer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Message {
    role: Role,
    content: String,
    /// Answered without the model (crisis support, clock, calculator): left out of the model's context.
    #[serde(default)]
    local: bool,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Chat {
    title: String,
    model: String,
    messages: Vec<Message>,
}

impl Chat {
    fn new(model: &str) -> Self {
        Chat {
            title: "New chat".into(),
            model: model.into(),
            messages: Vec::new(),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Saved {
    chats: Vec<Chat>,
    current: usize,
    model: String,
    temperature: f32,
    /// Read every reply aloud (replies to spoken questions are always read).
    speak_replies: bool,
    voice: String,
    voice_speed: f32,
}

impl Default for Saved {
    fn default() -> Self {
        Saved {
            chats: vec![Chat::new("otter-4-13")],
            current: 0,
            model: "otter-4-13".into(),
            temperature: 0.0,
            speak_replies: false,
            voice: voice::VOICES[0].0.into(),
            voice_speed: 1.0,
        }
    }
}

enum Event {
    Text(String),
    Done { tokens: usize, seconds: f32 },
    Failed(String),
}

struct Download {
    id: String,
    progress: Arc<models::Progress>,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

pub struct KaniApp {
    saved: Saved,
    input: String,
    markdown: CommonMarkCache,
    model: Option<(String, Arc<Model>)>,
    loading: Option<(String, Arc<Mutex<Option<Result<Model, String>>>>)>,
    download: Option<Download>,
    reply: Option<(usize, Receiver<Event>, Arc<AtomicBool>)>,
    status: String,
    error: Option<String>,
    show_settings: bool,
    logo: Option<egui::TextureHandle>,
    voice: Voice,
}

/// Voice chat state: the models' worker (started on first use), the microphone while listening, the speakers.
#[derive(Default)]
struct Voice {
    worker: Option<voice::Worker>,
    recorder: Option<voice::Recorder>,
    player: Option<voice::Player>,
    download: Option<Download>,
    transcribing: bool,
    /// The question was spoken, so read the reply aloud.
    answer_aloud: bool,
    /// (chat, message) being read aloud.
    reading: Option<(usize, usize)>,
}

impl Voice {
    fn worker(&mut self) -> &voice::Worker {
        self.worker.get_or_insert_with(voice::Worker::start)
    }

    fn speaking(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| w.synthesizing.load(Ordering::Relaxed))
            || self.player.as_ref().is_some_and(|p| p.playing())
    }
}

impl KaniApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut saved: Saved = cc
            .storage
            .and_then(|s| eframe::get_value(s, eframe::APP_KEY))
            .unwrap_or_default();
        if saved.chats.is_empty() {
            saved.chats.push(Chat::new(&saved.model));
        }
        saved.current = saved.current.min(saved.chats.len() - 1);
        // A reply cut off by quitting leaves a user message without an answer; drop the half-written reply only.
        for chat in &mut saved.chats {
            if chat
                .messages
                .last()
                .is_some_and(|m| m.role == Role::Assistant && m.content.is_empty())
            {
                chat.messages.pop();
            }
        }
        theme::install(&cc.egui_ctx);
        KaniApp {
            saved,
            input: String::new(),
            markdown: CommonMarkCache::default(),
            model: None,
            loading: None,
            download: None,
            reply: None,
            status: String::new(),
            error: None,
            show_settings: false,
            logo: None,
            voice: Voice::default(),
        }
    }

    fn chat(&mut self) -> &mut Chat {
        let i = self.saved.current;
        &mut self.saved.chats[i]
    }

    fn busy(&self) -> bool {
        self.reply.is_some()
    }

    fn start_download(&mut self, id: &str) {
        let progress = Arc::new(models::Progress::default());
        let result = Arc::new(Mutex::new(None));
        let (p, r, owned) = (progress.clone(), result.clone(), id.to_owned());
        std::thread::spawn(move || {
            let outcome = models::download(&owned, p);
            *r.lock().unwrap() = Some(outcome);
        });
        self.download = Some(Download {
            id: id.into(),
            progress,
            result,
        });
    }

    /// Load the chosen model in the background if it is downloaded and not loaded yet.
    fn ensure_model(&mut self) {
        let id = self.chat().model.clone();
        if self.model.as_ref().is_some_and(|(m, _)| *m == id)
            || self.loading.as_ref().is_some_and(|(m, _)| *m == id)
        {
            return;
        }
        if !models::is_downloaded(&id) {
            return;
        }
        let slot = Arc::new(Mutex::new(None));
        let (s, owned) = (slot.clone(), id.clone());
        std::thread::spawn(move || {
            *s.lock().unwrap() = Some(models::load(&owned));
        });
        self.model = None; // free the previous model's memory before the next one loads
        self.loading = Some((id, slot));
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(download) = &self.download {
            let finished = download.result.lock().unwrap().take();
            if let Some(result) = finished {
                if let Err(error) = result {
                    self.error = Some(format!("{}: {error}", models::entry(&download.id).name));
                }
                self.download = None;
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
        }
        if let Some((id, slot)) = &self.loading {
            let finished = slot.lock().unwrap().take();
            if let Some(result) = finished {
                match result {
                    Ok(model) => self.model = Some((id.clone(), Arc::new(model))),
                    Err(error) => self.error = Some(error),
                }
                self.loading = None;
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
        }
        if let Some((index, events, _)) = &self.reply {
            let index = *index;
            let mut finished = false;
            while let Ok(event) = events.try_recv() {
                let chat = &mut self.saved.chats[index];
                match event {
                    Event::Text(text) => {
                        if let Some(last) = chat.messages.last_mut() {
                            last.content.push_str(&text);
                        }
                    }
                    Event::Done { tokens, seconds } => {
                        if chat
                            .messages
                            .last()
                            .is_some_and(|m| m.content.trim().is_empty())
                        {
                            chat.messages.last_mut().unwrap().content =
                                "(No reply. Try asking another way.)".into();
                        }
                        self.status = if tokens > 0 {
                            format!(
                                "{tokens} tokens · {:.1} tokens/s",
                                tokens as f32 / seconds.max(0.01)
                            )
                        } else {
                            String::new()
                        };
                        finished = true;
                    }
                    Event::Failed(error) => {
                        if chat
                            .messages
                            .last()
                            .is_some_and(|m| m.role == Role::Assistant && m.content.is_empty())
                        {
                            chat.messages.pop();
                        }
                        self.error = Some(error);
                        finished = true;
                    }
                }
            }
            if finished {
                let aloud = std::mem::take(&mut self.voice.answer_aloud) || self.saved.speak_replies;
                self.reply = None;
                let chat = &self.saved.chats[index];
                if let Some(last) = chat.messages.last().filter(|m| aloud && m.role == Role::Assistant) {
                    let (text, at) = (last.content.clone(), (index, chat.messages.len() - 1));
                    self.read_aloud(&text, at);
                }
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(30));
            }
        }
        self.poll_voice(ctx);
    }

    fn poll_voice(&mut self, ctx: &egui::Context) {
        if let Some(download) = &self.voice.download {
            let finished = download.result.lock().unwrap().take();
            if let Some(result) = finished {
                match result {
                    Err(error) => self.error = Some(format!("Voice: {error}")),
                    Ok(()) => self.status = "Voice is ready. Click the microphone and speak.".into(),
                }
                self.voice.download = None;
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
        }
        if let Some(recorder) = &self.voice.recorder {
            if recorder.full() {
                self.finish_listening();
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(33));
            }
        }
        let mut heard = None;
        if let Some(worker) = &self.voice.worker {
            while let Ok(event) = worker.events.try_recv() {
                match event {
                    voice::Event::Heard(result) => heard = Some(result),
                    voice::Event::SpeakFailed(error) => {
                        self.voice.reading = None;
                        self.error = Some(error);
                    }
                }
            }
        }
        if let Some(result) = heard {
            self.voice.transcribing = false;
            match result {
                Ok(text) if text.trim().is_empty() || text.trim().trim_matches('.').is_empty() => {
                    self.error = Some("Kani didn't catch that. Try again a little closer to the microphone.".into());
                }
                Ok(text) => {
                    self.input = text;
                    self.voice.answer_aloud = true;
                    self.send();
                }
                Err(error) => self.error = Some(error),
            }
        }
        if self.voice.transcribing {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if self.voice.reading.is_some() {
            if self.voice.speaking() {
                ctx.request_repaint_after(std::time::Duration::from_millis(150));
            } else {
                self.voice.reading = None;
            }
        }
    }

    /// The microphone button: start listening, or stop and send what was said.
    fn toggle_listening(&mut self) {
        if self.voice.recorder.is_some() {
            self.finish_listening();
            return;
        }
        if let Some(reason) = voice::unavailable() {
            self.error = Some(reason.into());
            return;
        }
        if !voice::is_downloaded() {
            self.start_voice_download();
            return;
        }
        self.stop_reading();
        self.error = None;
        match voice::Recorder::start() {
            Ok(recorder) => self.voice.recorder = Some(recorder),
            Err(error) => self.error = Some(error),
        }
    }

    fn finish_listening(&mut self) {
        let Some(recorder) = self.voice.recorder.take() else { return };
        match recorder.finish() {
            Ok(audio) => {
                self.voice.worker().transcribe(audio);
                self.voice.transcribing = true;
            }
            Err(error) => self.error = Some(error),
        }
    }

    fn start_voice_download(&mut self) {
        if self.voice.download.is_some() {
            return;
        }
        let progress = Arc::new(models::Progress::default());
        let result = Arc::new(Mutex::new(None));
        let (p, r) = (progress.clone(), result.clone());
        std::thread::spawn(move || {
            *r.lock().unwrap() = Some(voice::download(p));
        });
        self.voice.download = Some(Download { id: "voice".into(), progress, result });
    }

    /// Read `text` aloud (message `at`), replacing anything being read now.
    fn read_aloud(&mut self, text: &str, at: (usize, usize)) {
        if voice::unavailable().is_some() || !voice::is_downloaded() {
            return;
        }
        if self.voice.player.is_none() {
            match voice::Player::start() {
                Ok(player) => self.voice.player = Some(player),
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
            }
        }
        self.voice.worker();
        let (voice, speed) = (self.saved.voice.clone(), self.saved.voice_speed);
        let Voice { worker: Some(worker), player: Some(player), .. } = &self.voice else { return };
        worker.speak(player, text, &voice, speed);
        self.voice.reading = Some(at);
    }

    fn stop_reading(&mut self) {
        if let Some(worker) = &self.voice.worker {
            worker.stop_speaking(self.voice.player.as_ref());
        }
        self.voice.reading = None;
    }

    fn send(&mut self) {
        let text = self.input.trim().to_owned();
        if text.is_empty() || self.busy() {
            return;
        }
        let Some((loaded, model)) = self.model.clone() else {
            return;
        };
        let index = self.saved.current;
        let temperature = self.saved.temperature;
        let chat = self.chat();
        if chat.model != loaded {
            return;
        }
        if chat.messages.is_empty() {
            chat.title = text.chars().take(40).collect::<String>().trim().to_owned();
        }
        chat.messages.push(Message {
            role: Role::User,
            content: text,
            local: false,
        });
        let turns: Vec<Turn> = context(&chat.messages);
        self.input.clear();
        self.error = None;
        self.status.clear();
        if let Some(answer) = local::local_answer(&turns) {
            self.chat().messages.push(Message {
                role: Role::Assistant,
                content: answer,
                local: true,
            });
            if let Some(user) = self.chat().messages.iter_mut().rev().nth(1) {
                user.local = true;
            }
            if std::mem::take(&mut self.voice.answer_aloud) || self.saved.speak_replies {
                let chat = self.chat();
                let (text, at) = (chat.messages.last().unwrap().content.clone(), chat.messages.len() - 1);
                self.read_aloud(&text, (index, at));
            }
            return;
        }
        self.chat().messages.push(Message {
            role: Role::Assistant,
            content: String::new(),
            local: false,
        });
        let entry = models::entry(&loaded);
        let settings = Settings {
            max_tokens: entry.max_tokens.min(model.config.context),
            temperature,
            top_k: 30,
        };
        let (sender, receiver) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let text_sender = sender.clone();
            let result = model.generate(&turns, settings, &stop_flag, |text| {
                let _ = text_sender.send(Event::Text(text.to_owned()));
            });
            let _ = sender.send(match result {
                Ok(usage) => Event::Done {
                    tokens: usage.output,
                    seconds: started.elapsed().as_secs_f32(),
                },
                Err(error) => Event::Failed(error),
            });
        });
        self.reply = Some((index, receiver, stop));
    }

    fn stop(&mut self) {
        if let Some((_, _, stop)) = &self.reply {
            stop.store(true, Ordering::Relaxed);
        }
    }

    fn new_chat(&mut self) {
        if self.chat().messages.is_empty() {
            return;
        }
        let model = self.saved.model.clone();
        self.stop_reading();
        self.saved.chats.insert(0, Chat::new(&model));
        if let Some((index, ..)) = &mut self.reply {
            *index += 1;
        }
        self.saved.current = 0;
    }

    fn logo(&mut self, ctx: &egui::Context) -> egui::TextureHandle {
        self.logo
            .get_or_insert_with(|| {
                let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon-256.png")).unwrap_or_default();
                let image = egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
                ctx.load_texture("kani-logo", image, egui::TextureOptions::LINEAR)
            })
            .clone()
    }

    /// Lets an empty strip of the window drag it (the macOS title bar is hidden behind the content).
    fn drag_strip(ui: &mut egui::Ui, size: egui::Vec2) {
        let (_, response) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        if response.drag_started() {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
        if response.double_clicked() {
            let maximized = ui.ctx().input(|i| i.viewport().maximized.unwrap_or(false));
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette(ui);
        let width = ui.available_width();
        Self::drag_strip(ui, egui::vec2(width, TITLE_BAR));
        let logo = self.logo(ui.ctx());
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.add(egui::Image::new(&logo).fit_to_exact_size(egui::vec2(26.0, 26.0)).corner_radius(7.0));
            ui.label(RichText::new("Kani").font(theme::serif(28.0)).color(p.ink));
        });
        ui.add_space(10.0);

        // New chat: a quiet card-like button with a drawn plus and the shortcut on the right.
        let (rect, response) = ui.allocate_exact_size(egui::vec2(width, 38.0), egui::Sense::click());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "New chat"));
        let fill = if response.hovered() { p.surface } else { p.surface.gamma_multiply(0.7) };
        ui.painter().rect(rect, 12.0, fill, egui::Stroke::new(1.0, p.line_strong), egui::StrokeKind::Inside);
        theme::plus(ui.painter(), rect.left_center() + egui::vec2(18.0, 0.0), p.ink2);
        ui.painter().text(rect.left_center() + egui::vec2(34.0, 0.0), egui::Align2::LEFT_CENTER, "New chat", theme::medium(14.0), p.ink);
        let shortcut = if cfg!(target_os = "macos") { "⌘N" } else { "Ctrl+N" };
        ui.painter().text(rect.right_center() - egui::vec2(12.0, 0.0), egui::Align2::RIGHT_CENTER, shortcut, egui::FontId::proportional(12.0), p.faint);
        if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
            self.new_chat();
        }

        ui.add_space(14.0);
        ui.label(RichText::new("Recent").font(theme::medium(12.0)).color(p.faint));
        ui.add_space(-2.0);
        let mut remove = None;
        let mut open_settings = false;
        let replying = self.reply.as_ref().map(|(i, ..)| *i);
        let list_height = ui.available_height() - 52.0;
        egui::ScrollArea::vertical().auto_shrink([false, false]).max_height(list_height).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for (i, chat) in self.saved.chats.iter().enumerate() {
                let selected = i == self.saved.current;
                let title = if chat.title.is_empty() { "New chat" } else { &chat.title };
                let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 34.0), egui::Sense::click());
                response.widget_info(|| egui::WidgetInfo::selected(egui::Role::ListItem, true, selected, title));
                let fill = if selected { p.surface } else if response.hovered() { p.line } else { Color32::TRANSPARENT };
                ui.painter().rect_filled(rect, 10.0, fill);
                if selected {
                    ui.painter().rect_stroke(rect, 10.0, egui::Stroke::new(1.0, p.line), egui::StrokeKind::Inside);
                }
                let galley = ui.painter().layout(
                    title.to_owned(),
                    if selected { theme::medium(14.0) } else { egui::FontId::proportional(14.0) },
                    if selected { p.ink } else { p.ink2 },
                    f32::INFINITY,
                );
                let text_rect = rect.shrink2(egui::vec2(12.0, 0.0));
                let clipped = ui.painter().with_clip_rect(text_rect);
                clipped.galley(egui::pos2(text_rect.left(), rect.center().y - galley.size().y / 2.0), galley.clone(), p.ink);
                if galley.size().x > text_rect.width() {
                    // fade the cut-off end into the row
                    let fade = egui::Rect::from_min_max(egui::pos2(text_rect.right() - 28.0, rect.top()), rect.right_bottom());
                    let base = if fill == Color32::TRANSPARENT { p.panel } else { fill };
                    let mut mesh = egui::Mesh::default();
                    mesh.colored_vertex(fade.left_top(), Color32::TRANSPARENT);
                    mesh.colored_vertex(fade.right_top(), base);
                    mesh.colored_vertex(fade.right_bottom(), base);
                    mesh.colored_vertex(fade.left_bottom(), Color32::TRANSPARENT);
                    mesh.add_triangle(0, 1, 2);
                    mesh.add_triangle(0, 2, 3);
                    ui.painter().add(mesh);
                }
                if response.clicked() {
                    self.saved.current = i;
                }
                response.context_menu(|ui| {
                    if ui.add_enabled(replying != Some(i), egui::Button::new("Delete chat")).clicked() {
                        remove = Some(i);
                        ui.close();
                    }
                });
            }
        });
        // Settings row at the bottom.
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.add_space(10.0);
            let (rect, response) = ui.allocate_exact_size(egui::vec2(width, 36.0), egui::Sense::click());
            response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Settings"));
            if response.hovered() {
                ui.painter().rect_filled(rect, 10.0, p.line);
            }
            theme::gear(ui.painter(), rect.left_center() + egui::vec2(18.0, 0.0), p.muted);
            ui.painter().text(rect.left_center() + egui::vec2(34.0, 0.0), egui::Align2::LEFT_CENTER, "Settings", theme::medium(14.0), p.ink2);
            if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                open_settings = true;
            }
        });
        if open_settings {
            self.show_settings = !self.show_settings;
        }
        if let Some(i) = remove {
            self.stop_reading();
            self.saved.chats.remove(i);
            if self.saved.chats.is_empty() {
                self.saved.chats.push(Chat::new(&self.saved.model));
            }
            if let Some((index, ..)) = &mut self.reply {
                if *index > i {
                    *index -= 1;
                }
            }
            if self.saved.current >= i && self.saved.current > 0 {
                self.saved.current -= 1;
            }
            self.saved.current = self.saved.current.min(self.saved.chats.len() - 1);
        }
    }

    fn settings(&mut self, ctx: &egui::Context) {
        let mut open = self.show_settings;
        egui::Window::new(RichText::new("Settings").font(theme::serif(26.0)))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .default_width(420.0)
            .show(ctx, |ui| {
                let p = theme::palette(ui);
                ui.set_width(420.0);
                ui.label(RichText::new("Creativity").font(theme::semibold(14.0)));
                ui.add(egui::Slider::new(&mut self.saved.temperature, 0.0..=1.5).show_value(true));
                ui.label(RichText::new("0 always gives the same, most likely reply. Higher is more varied.").color(p.muted).size(13.0));
                ui.add_space(8.0);
                ui.label(RichText::new("Models").font(theme::semibold(14.0)));
                for entry in models::CATALOG {
                    egui::Frame::new().fill(p.surface2.gamma_multiply(0.6)).corner_radius(12.0).inner_margin(egui::Margin::symmetric(12, 10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.label(RichText::new(entry.name).font(theme::medium(14.0)));
                                let state = if models::is_downloaded(entry.id) { "Downloaded · 307 MB" } else { "Not downloaded" };
                                ui.label(RichText::new(state).color(p.muted).size(12.0));
                            });
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if models::is_downloaded(entry.id) {
                                    let in_use = self.model.as_ref().is_some_and(|(id, _)| id == entry.id)
                                        || self.loading.as_ref().is_some_and(|(id, _)| id == entry.id);
                                    if ui.add_enabled(!in_use && self.download.is_none(), egui::Button::new("Delete")).on_disabled_hover_text("In use").clicked() {
                                        if let Err(error) = models::delete(entry.id) {
                                            self.error = Some(error.to_string());
                                        }
                                    }
                                } else if ui.add_enabled(self.download.is_none(), egui::Button::new("Download")).clicked() {
                                    self.start_download(entry.id);
                                }
                            });
                        });
                    });
                }
                ui.label(RichText::new(format!("Stored in {}", models::models_dir().display())).color(p.faint).size(11.5));
                ui.add_space(8.0);
                ui.label(RichText::new("Voice").font(theme::semibold(14.0)));
                egui::Frame::new().fill(p.surface2.gamma_multiply(0.6)).corner_radius(12.0).inner_margin(egui::Margin::symmetric(12, 10)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new("Talk and listen").font(theme::medium(14.0)));
                            let size = voice::total_bytes() / 1_000_000;
                            let state = if let Some(reason) = voice::unavailable() {
                                reason.to_owned()
                            } else if let Some(download) = &self.voice.download {
                                let done = download.progress.done.load(Ordering::Relaxed) / 1_000_000;
                                format!("Downloading · {done} of {size} MB")
                            } else if voice::is_downloaded() {
                                format!("Downloaded · {size} MB")
                            } else {
                                format!("Not downloaded · {size} MB")
                            };
                            ui.label(RichText::new(state).color(p.muted).size(12.0));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if voice::unavailable().is_some() {
                            } else if let Some(download) = &self.voice.download {
                                if ui.button("Cancel").clicked() {
                                    download.progress.cancel.store(true, Ordering::Relaxed);
                                }
                            } else if voice::is_downloaded() {
                                let in_use = self.voice.recorder.is_some() || self.voice.transcribing || self.voice.speaking();
                                if ui.add_enabled(!in_use, egui::Button::new("Delete")).on_disabled_hover_text("In use").clicked() {
                                    self.voice = Voice::default();
                                    if let Err(error) = voice::delete() {
                                        self.error = Some(error.to_string());
                                    }
                                }
                            } else if ui.button("Download").clicked() {
                                self.start_voice_download();
                            }
                        });
                    });
                    if voice::unavailable().is_none() && voice::is_downloaded() {
                        ui.add_space(6.0);
                        ui.checkbox(&mut self.saved.speak_replies, "Read every reply aloud (spoken questions are always answered aloud)");
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Voice").color(p.muted).size(13.0));
                            for (id, label) in voice::VOICES {
                                ui.radio_value(&mut self.saved.voice, id.to_string(), *label);
                            }
                            ui.add_space(8.0);
                            if ui.button("Try it").clicked() {
                                self.read_aloud("Hi, I'm Kani. Ask me anything, out loud.", (usize::MAX, 0));
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Speed").color(p.muted).size(13.0));
                            ui.add(egui::Slider::new(&mut self.saved.voice_speed, 0.7..=1.4).step_by(0.05).show_value(true));
                        });
                    }
                    ui.label(RichText::new("English only. Whisper base.en (OpenAI) listens and Kokoro-82M (hexgrad) speaks, on this computer: the sound is never sent anywhere.").color(p.faint).size(11.5));
                });
                ui.add_space(6.0);
                ui.label(RichText::new("Everything runs on this computer. Chats stay here and are never sent anywhere.").color(p.muted).size(13.0));
                ui.label(RichText::new(format!("Kani for desktop {} · Kelus Corp.", env!("CARGO_PKG_VERSION"))).color(p.faint).size(11.5));
            });
        self.show_settings = open;
    }

    /// The model chip in the top bar, with its menu, and whether the model is ready.
    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette(ui);
        let busy = self.busy();
        let id = self.chat().model.clone();
        let entry = models::entry(&id);
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            let galley = ui.painter().layout_no_wrap(entry.name.to_owned(), theme::medium(14.5), p.ink);
            let size = egui::vec2(galley.size().x + 44.0, 34.0);
            let (rect, response) = ui.allocate_exact_size(size, if busy { egui::Sense::hover() } else { egui::Sense::click() });
            response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, !busy, format!("Model: {}", entry.name)));
            let fill = if response.hovered() && !busy { p.line } else { Color32::TRANSPARENT };
            ui.painter().rect_filled(rect, 10.0, fill);
            ui.painter().galley(rect.left_center() + egui::vec2(12.0, -galley.size().y / 2.0), galley, p.ink);
            theme::chevron_down(ui.painter(), rect.right_center() - egui::vec2(16.0, 0.0), p.muted);
            let mut chosen = None;
            egui::Popup::menu(&response).width(320.0).show(|ui| {
                for option in models::CATALOG {
                    let selected = option.id == id;
                    let response = ui.add(
                        egui::Button::selectable(selected, RichText::new(option.name).font(theme::medium(14.0)))
                            .min_size(egui::vec2(300.0, 30.0)),
                    );
                    ui.label(RichText::new(option.blurb).color(p.muted).size(12.0));
                    if response.clicked() {
                        chosen = Some(option.id.to_owned());
                    }
                }
            });
            if let Some(chosen) = chosen {
                self.chat().model = chosen.clone();
                self.saved.model = chosen;
            }
            let id = self.chat().model.clone();
            if self.loading.as_ref().is_some_and(|(m, _)| *m == id) {
                ui.add(egui::Spinner::new().size(14.0).color(p.muted));
                ui.label(RichText::new("Loading").color(p.muted).size(13.0));
            } else if self.model.as_ref().is_some_and(|(m, _)| *m == id) {
                let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 3.5, p.ok);
                ui.label(RichText::new("On this device").color(p.muted).size(13.0));
            }
            Self::drag_strip(ui, egui::vec2(ui.available_width(), 34.0));
        });
    }

    /// Shown in place of the chat until the chosen model is on this computer.
    fn setup(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette(ui);
        let id = self.chat().model.clone();
        let entry = models::entry(&id);
        let logo = self.logo(ui.ctx());
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.5 - 230.0).max(16.0));
            ui.add(egui::Image::new(&logo).fit_to_exact_size(egui::vec2(64.0, 64.0)).corner_radius(16.0));
            ui.add_space(10.0);
            ui.label(RichText::new("Meet Kani").font(theme::serif(52.0)).color(p.ink));
            ui.label(RichText::new("Kelus Corp.'s AI assistant, running entirely on your computer.").color(p.muted).size(16.0));
            ui.add_space(22.0);
            let width = 380.0;
            egui::Frame::new()
                .fill(p.surface)
                .stroke(egui::Stroke::new(1.0, p.line_strong))
                .corner_radius(20.0)
                .inner_margin(egui::Margin::same(22))
                .shadow(egui::Shadow { offset: [0, 12], blur: 36, spread: 0, color: Color32::from_black_alpha(if ui.visuals().dark_mode { 70 } else { 18 }) })
                .show(ui, |ui| {
                    ui.set_width(width);
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new(entry.name).font(theme::semibold(18.0)));
                        ui.label(RichText::new(entry.blurb).color(p.muted).size(13.5));
                        ui.add_space(14.0);
                        match &self.download {
                            Some(download) if download.id == id => {
                                let done = download.progress.done.load(Ordering::Relaxed) as f32;
                                let total = download.progress.total.load(Ordering::Relaxed).max(1) as f32;
                                ui.add(egui::ProgressBar::new(done / total).desired_width(width).desired_height(8.0).fill(p.accent).corner_radius(4.0));
                                ui.label(RichText::new(format!("{:.0} of {:.0} MB", done / 1e6, total / 1e6)).color(p.muted).size(13.0));
                                if ui.button("Cancel").clicked() {
                                    download.progress.cancel.store(true, Ordering::Relaxed);
                                }
                            }
                            Some(_) => {
                                ui.label(RichText::new("Another model is downloading…").color(p.muted));
                            }
                            None => {
                                let label = format!("Download {} ({} MB)", entry.name, entry.bytes / 1_000_000);
                                let button = egui::Button::new(RichText::new(&label).font(theme::semibold(15.0)).color(p.accent_ink))
                                    .fill(p.accent)
                                    .corner_radius(999.0)
                                    .min_size(egui::vec2(width, 44.0));
                                if ui.add(button).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                    self.start_download(&id);
                                }
                            }
                        }
                    });
                });
            ui.add_space(14.0);
            ui.label(RichText::new("One download. Then it works offline, and nothing you type leaves this computer.").color(p.faint).size(12.5));
        });
    }

    fn conversation(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette(ui);
        let index = self.saved.current;
        let replying = self.reply.as_ref().is_some_and(|(i, ..)| *i == index);
        let width = (ui.available_width() - 48.0).min(MAX_WIDTH);
        let logo = self.logo(ui.ctx());
        let markdown = &mut self.markdown;
        let chat = &self.saved.chats[index];
        let mut suggestion = None;
        let mut listen = None;
        let reading = self.voice.reading.filter(|(c, _)| *c == index).map(|(_, m)| m);
        let can_listen = voice::unavailable().is_none() && voice::is_downloaded();
        egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.set_max_width(width);
                if chat.messages.is_empty() {
                    ui.add_space((ui.available_height() * 0.5 - 150.0).max(24.0));
                    ui.label(RichText::new("What can I help with?").font(theme::serif(50.0)).color(p.ink));
                    ui.label(RichText::new(models::entry(&chat.model).blurb).color(p.muted).size(14.5));
                    ui.add_space(22.0);
                    let ideas: &[&str] = if chat.model.starts_with("cide") { CODE_IDEAS } else { CHAT_IDEAS };
                    let chip = ((width - 12.0) / 2.0).min(300.0);
                    for row in ideas.chunks(2) {
                        ui.horizontal(|ui| {
                            ui.add_space((ui.available_width() - chip * 2.0 - 12.0).max(0.0) / 2.0);
                            ui.spacing_mut().item_spacing.x = 12.0;
                            for idea in row {
                                let (rect, response) = ui.allocate_exact_size(egui::vec2(chip, 52.0), egui::Sense::click());
                                response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, *idea));
                                let fill = if response.hovered() { p.surface } else { p.surface.gamma_multiply(0.6) };
                                ui.painter().rect(rect, 14.0, fill, egui::Stroke::new(1.0, p.line_strong), egui::StrokeKind::Inside);
                                let galley = ui.painter().layout(idea.to_string(), egui::FontId::proportional(13.5), p.ink2, chip - 28.0);
                                ui.painter().galley(egui::pos2(rect.left() + 14.0, rect.center().y - galley.size().y / 2.0), galley, p.ink2);
                                if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                    suggestion = Some(idea.to_string());
                                }
                            }
                        });
                        ui.add_space(4.0);
                    }
                }
                ui.add_space(18.0);
                for (i, message) in chat.messages.iter().enumerate() {
                    match message.role {
                        Role::User => {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                                egui::Frame::new()
                                    .fill(p.surface2)
                                    .corner_radius(egui::CornerRadius { nw: 20, ne: 20, sw: 20, se: 6 })
                                    .inner_margin(egui::Margin::symmetric(16, 11))
                                    .show(ui, |ui| {
                                        ui.set_max_width(width * 0.72);
                                        ui.label(RichText::new(&message.content).color(p.ink));
                                    });
                            });
                            ui.add_space(14.0);
                        }
                        Role::Assistant => {
                            ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                                ui.horizontal(|ui| {
                                    ui.add(egui::Image::new(&logo).fit_to_exact_size(egui::vec2(22.0, 22.0)).corner_radius(6.0));
                                    ui.label(RichText::new(if message.local { "Kani · answered on device" } else { "Kani" }).font(theme::medium(13.0)).color(p.muted));
                                });
                                if message.content.is_empty() && replying {
                                    theme::thinking(ui);
                                } else {
                                    egui::Frame::new().inner_margin(egui::Margin { left: 30, right: 0, top: 0, bottom: 0 }).show(ui, |ui| {
                                        ui.set_max_width(width - 30.0);
                                        CommonMarkViewer::new().max_image_width(Some((width - 30.0) as usize)).show(ui, markdown, &message.content);
                                        if !(replying && i + 1 == chat.messages.len()) {
                                            ui.horizontal(|ui| {
                                                let copy = ui.add(egui::Button::new(RichText::new("Copy").size(12.0).color(p.faint)).frame(false));
                                                if copy.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                                    ui.ctx().copy_text(message.content.clone());
                                                }
                                                if can_listen {
                                                    let label = if reading == Some(i) { "Stop reading" } else { "Read aloud" };
                                                    let read = ui.add(egui::Button::new(RichText::new(label).size(12.0).color(p.faint)).frame(false));
                                                    if read.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                                        listen = Some(i);
                                                    }
                                                }
                                            });
                                        }
                                    });
                                }
                            });
                            ui.add_space(18.0);
                        }
                    }
                }
            });
        });
        if let Some(text) = suggestion {
            self.input = text;
            self.send();
        }
        if let Some(i) = listen {
            if reading == Some(i) {
                self.stop_reading();
            } else {
                let text = self.saved.chats[index].messages[i].content.clone();
                self.read_aloud(&text, (index, i));
            }
        }
    }

    /// Click to speak, click again to send (or Cmd/Ctrl+Shift+Space). Red with a ring that follows your voice while
    /// listening; a spinner while the words are worked out.
    fn mic_button(&mut self, ui: &mut egui::Ui, enabled: bool) {
        let p = theme::palette(ui);
        if self.voice.transcribing {
            ui.add_sized([36.0, 36.0], egui::Spinner::new().size(18.0).color(p.muted));
            return;
        }
        let listening = self.voice.recorder.is_some();
        let downloading = self.voice.download.is_some();
        let enabled = (enabled || listening) && !downloading;
        let (rect, response) = ui.allocate_exact_size(egui::vec2(36.0, 36.0), if enabled { egui::Sense::click() } else { egui::Sense::hover() });
        let label = if listening { "Stop listening and send" } else { "Speak" };
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, enabled, label));
        let painter = ui.painter_at(rect.expand(8.0));
        if let Some(recorder) = &self.voice.recorder {
            let level = recorder.level().sqrt();
            painter.circle_filled(rect.center(), 18.0 + 6.0 * level, p.danger.gamma_multiply(0.22));
            painter.circle_filled(rect.center(), 18.0, p.danger);
            painter.rect_filled(egui::Rect::from_center_size(rect.center(), egui::vec2(10.0, 10.0)), 2.5, Color32::WHITE);
        } else {
            if response.hovered() && enabled {
                painter.circle_filled(rect.center(), 18.0, p.line);
            }
            theme::mic(&painter, rect.center(), if enabled { p.ink2 } else { p.faint });
        }
        let hover = if let Some(reason) = voice::unavailable() {
            reason.to_owned()
        } else if downloading {
            "Downloading the voice models…".into()
        } else if !voice::is_downloaded() {
            format!("Talk to Kani: click to download the voice models ({} MB, once)", voice::total_bytes() / 1_000_000)
        } else if listening {
            "Click to stop and send".into()
        } else {
            let shortcut = if cfg!(target_os = "macos") { "⌘⇧Space" } else { "Ctrl+Shift+Space" };
            format!("Speak ({shortcut})")
        };
        let response = response.on_hover_text(hover);
        if response.on_hover_cursor(if enabled { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default }).clicked() {
            self.toggle_listening();
        }
    }

    fn composer(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette(ui);
        let id = self.chat().model.clone();
        let ready = self.model.as_ref().is_some_and(|(m, _)| *m == id);
        let busy = self.busy();
        let width = (ui.available_width() - 48.0).min(MAX_WIDTH);
        ui.vertical_centered(|ui| {
            ui.set_max_width(width);
            if let Some(error) = self.error.clone() {
                egui::Frame::new().fill(p.danger.gamma_multiply(0.12)).corner_radius(12.0).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(error).color(p.danger).size(13.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(RichText::new("Dismiss").size(12.5)).frame(false)).clicked() {
                                self.error = None;
                            }
                        });
                    });
                });
            }
            egui::Frame::new()
                .fill(p.surface)
                .stroke(egui::Stroke::new(1.0, p.line_strong))
                .corner_radius(24.0)
                .inner_margin(egui::Margin { left: 18, right: 10, top: 12, bottom: 10 })
                .shadow(egui::Shadow { offset: [0, 10], blur: 34, spread: 0, color: Color32::from_black_alpha(if ui.visuals().dark_mode { 60 } else { 16 }) })
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let name = models::entry(&id).name;
                    let hint = if self.voice.recorder.is_some() {
                        "Listening… click the microphone again to send".into()
                    } else if self.voice.transcribing {
                        "Turning what you said into text…".into()
                    } else if ready {
                        format!("Message {name}")
                    } else {
                        "Getting the model ready…".into()
                    };
                    let edit = egui::TextEdit::multiline(&mut self.input)
                        .hint_text(RichText::new(hint).color(p.faint))
                        .font(egui::FontId::proportional(15.5))
                        .desired_rows(1)
                        .desired_width(ui.available_width())
                        .frame(egui::Frame::NONE)
                        .return_key(egui::KeyboardShortcut::new(egui::Modifiers::SHIFT, egui::Key::Enter));
                    let response = ui.add(edit);
                    let enter = response.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
                    ui.horizontal(|ui| {
                        let note = if let Some(recorder) = &self.voice.recorder {
                            format!("Listening · {:.0}s of 30", recorder.started.elapsed().as_secs_f32().floor())
                        } else if let Some(download) = &self.voice.download {
                            let done = download.progress.done.load(Ordering::Relaxed) as f32;
                            let total = download.progress.total.load(Ordering::Relaxed).max(1) as f32;
                            format!("Downloading voice models · {:.0} of {:.0} MB", done / 1e6, total / 1e6)
                        } else {
                            "Enter to send · Shift+Enter for a new line".into()
                        };
                        ui.label(RichText::new(note).color(p.faint).size(12.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if busy {
                                if theme::round_button(ui, "Stop", true, p.ink, theme::square).clicked() {
                                    self.stop();
                                }
                            } else {
                                let can = ready && !self.input.trim().is_empty();
                                let send = theme::round_button(ui, "Send", can, p.accent, theme::arrow_up);
                                if send.clicked() || (enter && can) {
                                    self.send();
                                    response.request_focus();
                                }
                            }
                            ui.add_space(2.0);
                            self.mic_button(ui, ready && !busy);
                        });
                    });
                });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Kani is a small model and makes mistakes. Check important answers.").color(p.faint).size(11.5));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(&self.status).color(p.faint).size(11.5));
                });
            });
        });
    }
}

const TITLE_BAR: f32 = if cfg!(target_os = "macos") { 34.0 } else { 8.0 };
const MAX_WIDTH: f32 = 760.0;
const CHAT_IDEAS: &[&str] = &[
    "Explain how rainbows form",
    "Write a short poem about the sea",
    "Give me three easy dinner ideas",
    "What is 15% of 80?",
];
const CODE_IDEAS: &[&str] = &[
    "Make a landing page for a bakery",
    "Write a Python function that checks for primes",
    "Build a to-do list component in React",
    "Write a bash script that backs up a folder",
];

/// The turns the model sees: user/assistant pairs, without those answered locally, ending with the new message.
fn context(messages: &[Message]) -> Vec<Turn> {
    let mut turns = Vec::new();
    let (last, earlier) = messages.split_last().expect("a new message");
    for pair in earlier.chunks(2) {
        if let [user, reply] = pair {
            if !user.local && !reply.local && !reply.content.trim().is_empty() {
                turns.push(Turn {
                    role: Role::User,
                    content: user.content.clone(),
                });
                turns.push(Turn {
                    role: Role::Assistant,
                    content: reply.content.clone(),
                });
            }
        }
    }
    // Keep the last fifteen turns, as the website does; prepare_prompt trims more if the context is short.
    let keep = turns.len().saturating_sub(14);
    let mut turns = turns.split_off(keep - keep % 2);
    turns.push(Turn {
        role: Role::User,
        content: last.content.clone(),
    });
    turns
}

impl eframe::App for KaniApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.saved);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        self.poll(ctx);
        self.ensure_model();
        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::N)) {
            self.new_chat();
        }
        let current = self.chat().model.clone();
        let ready = self.model.as_ref().is_some_and(|(m, _)| *m == current);
        if ctx.input(|i| i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::Space))
            && (self.voice.recorder.is_some() || (ready && !self.busy() && !self.voice.transcribing))
        {
            self.toggle_listening();
        }
        if self.voice.reading.is_some() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.stop_reading();
        }
        let p = theme::palette(ui);
        egui::Panel::left("chats")
            .resizable(true)
            .default_size(260.0)
            .size_range(200.0..=380.0)
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(p.panel).inner_margin(egui::Margin { left: 12, right: 12, top: 0, bottom: 0 }))
            .show(ui, |ui| self.sidebar(ui));
        egui::Panel::top("bar")
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin { left: 8, right: 8, top: if cfg!(target_os = "macos") { 10 } else { 8 }, bottom: 4 }))
            .show(ui, |ui| self.top_bar(ui));
        let id = self.chat().model.clone();
        let downloaded = models::is_downloaded(&id);
        if downloaded {
            egui::Panel::bottom("composer")
                .show_separator_line(false)
                .frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin { left: 0, right: 0, top: 6, bottom: 12 }))
                .show(ui, |ui| self.composer(ui));
        }
        egui::CentralPanel::default().frame(egui::Frame::new().fill(p.bg)).show(ui, |ui| {
            if downloaded {
                self.conversation(ui);
            } else {
                self.setup(ui);
            }
        });
        if self.show_settings {
            self.settings(ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    fn settle(harness: &mut Harness<'_, KaniApp>, done: impl Fn(&KaniApp) -> bool) {
        let started = Instant::now();
        while !done(harness.state()) {
            assert!(started.elapsed().as_secs() < 120, "timed out");
            harness.step();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        harness.run_steps(3);
    }

    /// One test, because KANI_MODEL_DIR is process-wide.
    #[test]
    fn window_flows() {
        // No models yet: the download screen shows, and nothing else breaks.
        let empty = std::env::temp_dir().join(format!("kani-desktop-test-{}", std::process::id()));
        unsafe { std::env::set_var("KANI_MODEL_DIR", &empty) };
        let mut harness = Harness::builder()
            .with_size(egui::vec2(1000.0, 700.0))
            .build_eframe(|cc| KaniApp::new(cc));
        harness.run_steps(3);
        harness.get_by_label("Download Kani Otter 4.13 (307 MB)");
        if let Ok(dir) = std::env::var("KANI_SNAPSHOT_DIR") {
            harness.render().unwrap().save(std::path::Path::new(&dir).join("setup.png")).unwrap();
        }

        // With the website's model files: load, reply, answer locally, switch models and start a new chat.
        let site = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../site/models");
        unsafe { std::env::set_var("KANI_MODEL_DIR", &site) };
        let mut harness = Harness::builder()
            .with_size(egui::vec2(1000.0, 700.0))
            .build_eframe(|cc| KaniApp::new(cc));
        settle(&mut harness, |app| app.model.is_some());
        if let Ok(dir) = std::env::var("KANI_SNAPSHOT_DIR") {
            harness.render().unwrap().save(std::path::Path::new(&dir).join("empty.png")).unwrap();
        }
        harness.state_mut().input = "hi who are you".into();
        harness.run_steps(2);
        harness.get_by_label("Speak");
        harness.get_by_label("Send").click();
        harness.run_steps(2);
        assert!(harness.state().busy());
        settle(&mut harness, |app| !app.busy());
        let reply = harness.state().saved.chats[0]
            .messages
            .last()
            .unwrap()
            .content
            .clone();
        assert!(reply.contains("Kani"), "reply: {reply}");
        assert_eq!(harness.state().saved.chats[0].title, "hi who are you");

        harness.state_mut().input = "what is 12 * 12".into();
        harness.run_steps(2);
        harness.get_by_label("Send").click();
        harness.run_steps(3);
        let messages = &harness.state().saved.chats[0].messages;
        assert_eq!(messages.last().unwrap().content, "12 * 12 = 144");
        assert!(messages.last().unwrap().local);
        assert_eq!(
            context(&[
                messages[0].clone(),
                messages[1].clone(),
                messages[2].clone(),
                messages[3].clone(),
                Message {
                    role: Role::User,
                    content: "next".into(),
                    local: false
                }
            ])
            .len(),
            3
        );

        harness.state_mut().new_chat();
        harness.state_mut().chat().model = "cide-5-1".into();
        settle(&mut harness, |app| {
            app.model.as_ref().is_some_and(|(id, _)| id == "cide-5-1")
        });
        harness.state_mut().input = "Write a Python function that adds two numbers.".into();
        harness.run_steps(2);
        harness.get_by_label("Send").click();
        harness.run_steps(2);
        assert!(harness.state().busy());
        settle(&mut harness, |app| !app.busy());
        let code = harness.state().saved.chats[0]
            .messages
            .last()
            .unwrap()
            .content
            .clone();
        assert!(code.contains("def "), "reply: {code}");
        assert_eq!(harness.state().saved.chats.len(), 2);
        if let Ok(dir) = std::env::var("KANI_SNAPSHOT_DIR") {
            harness.run_steps(5);
            let image = harness.render().expect("render");
            image
                .save(std::path::Path::new(&dir).join("cide.png"))
                .unwrap();
            harness.state_mut().saved.current = 1;
            harness.run_steps(5);
            harness
                .render()
                .unwrap()
                .save(std::path::Path::new(&dir).join("otter.png"))
                .unwrap();
            harness.ctx.set_theme(egui::Theme::Dark);
            harness.run_steps(5);
            harness.render().unwrap().save(std::path::Path::new(&dir).join("otter-dark.png")).unwrap();
            harness.ctx.set_theme(egui::Theme::Light);
            harness.state_mut().show_settings = true;
            harness.run_steps(5);
            harness
                .render()
                .unwrap()
                .save(std::path::Path::new(&dir).join("settings.png"))
                .unwrap();
        }
        let _ = std::fs::remove_dir(&empty);
    }
}
