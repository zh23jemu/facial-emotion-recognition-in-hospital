from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from hospital_emotion_recognition.alerts.notifier import AlertDispatcher
from hospital_emotion_recognition.alerts.risk import estimate_intensity, judge_risk, now_iso
from hospital_emotion_recognition.config import load_config
from hospital_emotion_recognition.inference.predictor import EmotionPredictor
from hospital_emotion_recognition.inference.realtime import _haar_detector, crop_face, detect_faces
from hospital_emotion_recognition.storage.database import EmotionEvent, EventStore


RISK_COLORS = {
    "low": "#22c55e",
    "medium": "#f59e0b",
    "high": "#ef4444",
}


def read_image_bgr(path: str | Path):
    file_path = Path(path)
    try:
        data = np.fromfile(str(file_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is not None:
            return image
    except Exception:
        pass

    try:
        pil_image = Image.open(file_path).convert("RGB")
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


class HospitalEmotionGUI:
    def __init__(self, root: tk.Tk, config_path: str = "configs/default.yaml") -> None:
        self.root = root
        self.config_path = config_path
        self.config = load_config(config_path)
        self.root.title("面向医院场景的实时人脸情绪识别系统")
        self.root.geometry("1360x860")
        self.root.minsize(1180, 760)
        self.root.configure(bg="#0f172a")

        self.predictor: EmotionPredictor | None = None
        self.capture: cv2.VideoCapture | None = None
        self.camera_thread: threading.Thread | None = None
        self.running = threading.Event()
        self.frame_queue: queue.Queue[Image.Image] = queue.Queue(maxsize=2)
        self.event_queue: queue.Queue[EmotionEvent] = queue.Queue()
        self.previous_confidence: dict[str, float] = {}
        self.active_location = self.location_var.get() if hasattr(self, "location_var") else "outpatient_waiting_area"
        self.current_photo: ImageTk.PhotoImage | None = None
        self.detector = _haar_detector()
        self.store = EventStore(self.config.alerts.sqlite_path, self.config.alerts.csv_dir)
        self.dispatcher = AlertDispatcher(
            store=self.store,
            cooldown_seconds=self.config.alerts.cooldown_seconds,
            enable_sms=self.config.alerts.enable_sms,
            enable_app_push=self.config.alerts.enable_app_push,
        )

        self.checkpoints = self._find_checkpoints()
        default_checkpoint = str(Path(self.config.inference.checkpoint))
        if default_checkpoint not in self.checkpoints and self.checkpoints:
            default_checkpoint = self.checkpoints[0]

        self.checkpoint_var = tk.StringVar(value=default_checkpoint)
        self.location_var = tk.StringVar(value="outpatient_waiting_area")
        self.camera_index_var = tk.IntVar(value=self.config.inference.camera_index)
        self.status_var = tk.StringVar(value="模型未加载")
        self.model_var = tk.StringVar(value="-")
        self.emotion_var = tk.StringVar(value="-")
        self.raw_emotion_var = tk.StringVar(value="-")
        self.confidence_var = tk.StringVar(value="-")
        self.intensity_var = tk.StringVar(value="-")
        self.risk_var = tk.StringVar(value="-")
        self.message_var = tk.StringVar(value="请选择模型后开始检测")

        self._setup_style()
        self._build_layout()
        self._refresh_history()
        self._poll_ui_queues()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _setup_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("App.TFrame", background="#0f172a")
        style.configure("Panel.TFrame", background="#111827")
        style.configure("Card.TFrame", background="#1f2937")
        style.configure("Title.TLabel", background="#0f172a", foreground="#f8fafc", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Subtle.TLabel", background="#111827", foreground="#94a3b8", font=("Microsoft YaHei UI", 10))
        style.configure("PanelTitle.TLabel", background="#111827", foreground="#e5e7eb", font=("Microsoft YaHei UI", 12, "bold"))
        style.configure("Value.TLabel", background="#1f2937", foreground="#f8fafc", font=("Microsoft YaHei UI", 20, "bold"))
        style.configure("SmallValue.TLabel", background="#1f2937", foreground="#cbd5e1", font=("Microsoft YaHei UI", 11))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=(12, 8), background="#2563eb", foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", "#1d4ed8"), ("disabled", "#334155")])
        style.configure("Ghost.TButton", font=("Microsoft YaHei UI", 10), padding=(12, 8), background="#1f2937", foreground="#e5e7eb")
        style.map("Ghost.TButton", background=[("active", "#374151")])
        style.configure("Danger.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=(12, 8), background="#b91c1c", foreground="#ffffff")
        style.map("Danger.TButton", background=[("active", "#991b1b")])
        style.configure("TCombobox", fieldbackground="#020617", background="#1f2937", foreground="#e5e7eb", arrowcolor="#e5e7eb")
        style.configure("Treeview", background="#0b1220", fieldbackground="#0b1220", foreground="#d1d5db", rowheight=30, borderwidth=0)
        style.configure("Treeview.Heading", background="#1f2937", foreground="#f8fafc", font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Treeview", background=[("selected", "#2563eb")], foreground=[("selected", "#ffffff")])

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.columnconfigure(2, weight=0)
        self.root.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self.root, style="Panel.TFrame", padding=18)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(14, 7), pady=14)
        sidebar.columnconfigure(0, weight=1)

        ttk.Label(sidebar, text="医院情绪识别", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(sidebar, text="实时检测 / 预警 / 历史追溯", style="Subtle.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 18))

        self._field(sidebar, 2, "模型 checkpoint", self._checkpoint_widget(sidebar))
        ttk.Button(sidebar, text="加载模型", style="Accent.TButton", command=self.load_model).grid(row=4, column=0, sticky="ew", pady=(8, 18))

        self._field(sidebar, 5, "场景位置", ttk.Entry(sidebar, textvariable=self.location_var, width=28))
        self._field(sidebar, 7, "摄像头编号", ttk.Spinbox(sidebar, from_=0, to=8, textvariable=self.camera_index_var, width=8))

        ttk.Button(sidebar, text="开始实时检测", style="Accent.TButton", command=self.start_camera).grid(row=9, column=0, sticky="ew", pady=(18, 8))
        ttk.Button(sidebar, text="停止检测", style="Danger.TButton", command=self.stop_camera).grid(row=10, column=0, sticky="ew", pady=8)
        ttk.Button(sidebar, text="识别单张图片", style="Ghost.TButton", command=self.open_image).grid(row=11, column=0, sticky="ew", pady=(18, 8))
        ttk.Button(sidebar, text="导出历史 CSV", style="Ghost.TButton", command=self.export_csv).grid(row=12, column=0, sticky="ew", pady=8)
        ttk.Button(sidebar, text="刷新历史", style="Ghost.TButton", command=self._refresh_history).grid(row=13, column=0, sticky="ew", pady=8)

        ttk.Label(sidebar, textvariable=self.status_var, style="Subtle.TLabel", wraplength=230).grid(row=14, column=0, sticky="ew", pady=(24, 0))

        center = ttk.Frame(self.root, style="App.TFrame")
        center.grid(row=0, column=1, sticky="nsew", padx=7, pady=14)
        center.columnconfigure(0, weight=1)
        center.rowconfigure(1, weight=1)

        ttk.Label(center, text="实时视频流", style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 12))
        video_panel = ttk.Frame(center, style="Panel.TFrame", padding=14)
        video_panel.grid(row=1, column=0, sticky="nsew")
        video_panel.columnconfigure(0, weight=1)
        video_panel.rowconfigure(0, weight=1)

        self.video_label = tk.Label(
            video_panel,
            text="等待视频输入",
            bg="#020617",
            fg="#64748b",
            font=("Microsoft YaHei UI", 22, "bold"),
            relief="flat",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        history_panel = ttk.Frame(center, style="Panel.TFrame", padding=14)
        history_panel.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        history_panel.columnconfigure(0, weight=1)
        ttk.Label(history_panel, text="最近识别与预警记录", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.history_tree = ttk.Treeview(
            history_panel,
            columns=("time", "location", "emotion", "intensity", "risk", "alert"),
            show="headings",
            height=7,
        )
        columns = {
            "time": ("时间", 150),
            "location": ("位置", 180),
            "emotion": ("情绪", 150),
            "intensity": ("强度", 70),
            "risk": ("风险", 70),
            "alert": ("预警", 70),
        }
        for key, (title, width) in columns.items():
            self.history_tree.heading(key, text=title)
            self.history_tree.column(key, width=width, anchor="center")
        self.history_tree.grid(row=1, column=0, sticky="ew")

        right = ttk.Frame(self.root, style="Panel.TFrame", padding=18)
        right.grid(row=0, column=2, sticky="ns", padx=(7, 14), pady=14)
        right.columnconfigure(0, weight=1)

        ttk.Label(right, text="识别状态", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 12))
        self._status_card(right, 1, "模型", self.model_var)
        self._status_card(right, 2, "医院核心情绪", self.emotion_var)
        self._status_card(right, 3, "原始表情", self.raw_emotion_var)
        self._status_card(right, 4, "置信度", self.confidence_var)
        self._status_card(right, 5, "情绪强度", self.intensity_var)
        self.risk_card = self._status_card(right, 6, "风险等级", self.risk_var)

        msg_frame = ttk.Frame(right, style="Card.TFrame", padding=14)
        msg_frame.grid(row=7, column=0, sticky="ew", pady=(16, 0))
        ttk.Label(msg_frame, text="提示信息", style="SmallValue.TLabel").grid(row=0, column=0, sticky="w")
        tk.Label(
            msg_frame,
            textvariable=self.message_var,
            bg="#1f2937",
            fg="#cbd5e1",
            font=("Microsoft YaHei UI", 10),
            wraplength=250,
            justify="left",
        ).grid(row=1, column=0, sticky="ew", pady=(8, 0))

    def _checkpoint_widget(self, parent: ttk.Frame) -> ttk.Combobox:
        widget = ttk.Combobox(parent, textvariable=self.checkpoint_var, values=self.checkpoints, width=32, state="readonly")
        return widget

    def _field(self, parent: ttk.Frame, row: int, label: str, widget: tk.Widget) -> None:
        ttk.Label(parent, text=label, style="Subtle.TLabel").grid(row=row, column=0, sticky="w", pady=(8, 4))
        widget.grid(row=row + 1, column=0, sticky="ew")

    def _status_card(self, parent: ttk.Frame, row: int, title: str, variable: tk.StringVar) -> ttk.Frame:
        frame = ttk.Frame(parent, style="Card.TFrame", padding=14)
        frame.grid(row=row, column=0, sticky="ew", pady=7)
        ttk.Label(frame, text=title, style="SmallValue.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(frame, textvariable=variable, style="Value.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        return frame

    def _find_checkpoints(self) -> list[str]:
        candidates = []
        root_best = Path("outputs/experiments/best_model.pt")
        if root_best.exists():
            candidates.append(str(root_best))
        for path in sorted(Path("outputs/experiments").glob("*/best_model.pt")):
            candidates.append(str(path))
        return candidates or [str(Path(self.config.inference.checkpoint))]

    def load_model(self) -> None:
        checkpoint = Path(self.checkpoint_var.get())
        if not checkpoint.exists():
            messagebox.showerror("模型不存在", f"找不到模型文件：\n{checkpoint}")
            return
        self.status_var.set("正在加载模型，请稍等...")
        self.root.update_idletasks()
        try:
            self.predictor = EmotionPredictor(checkpoint)
        except Exception as exc:
            self.predictor = None
            messagebox.showerror("模型加载失败", str(exc))
            self.status_var.set("模型加载失败")
            return
        self.model_var.set(self.predictor.model_name)
        self.status_var.set(f"模型已加载：{checkpoint}")
        self.message_var.set("模型加载完成，可以开始实时检测")

    def start_camera(self) -> None:
        if self.running.is_set():
            return
        if self.predictor is None:
            self.load_model()
        if self.predictor is None:
            return

        self.capture = cv2.VideoCapture(int(self.camera_index_var.get()))
        if not self.capture.isOpened():
            messagebox.showerror("摄像头错误", "无法打开摄像头，请检查编号或权限。")
            self.capture = None
            return

        self.running.set()
        self.active_location = self.location_var.get().strip() or "outpatient_waiting_area"
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        self.status_var.set("实时检测中")
        self.message_var.set("正在分析视频流")

    def stop_camera(self) -> None:
        self.running.clear()
        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=1.5)
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.video_label.configure(image="", text="检测已停止")
        self.status_var.set("检测已停止")

    def _camera_loop(self) -> None:
        assert self.capture is not None
        next_predict_at = 0.0
        overlay_results: list[dict[str, object]] = []
        while self.running.is_set():
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.05)
                continue

            now = time.time()
            if now >= next_predict_at and self.predictor is not None:
                overlay_results = self._predict_frame(frame)
                next_predict_at = now + max(0.2, float(self.config.inference.update_interval_seconds))

            display_frame = self._draw_overlays(frame.copy(), overlay_results)
            image = self._frame_to_pil(display_frame)
            self._push_frame(image)
            time.sleep(0.015)

    def _predict_frame(self, frame) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        for index, box in enumerate(detect_faces(frame, self.detector)):
            person_id = f"face_{index}"
            face = crop_face(frame, box, padding=self.config.dataset.crop_padding)
            result = self._predict_image(face, person_id=person_id, location=self.active_location, persist=True)
            result["box"] = box
            results.append(result)
        return results

    def _predict_image(self, image: Image.Image, person_id: str, location: str, persist: bool) -> dict[str, object]:
        if self.predictor is None:
            raise RuntimeError("Model is not loaded")
        prediction = self.predictor.predict_pil(image)
        confidence = float(prediction["confidence"])
        raw_emotion = str(prediction["raw_emotion"])
        hospital_emotion = str(prediction["hospital_emotion"])
        intensity = estimate_intensity(confidence, hospital_emotion, self.previous_confidence.get(person_id))
        self.previous_confidence[person_id] = confidence
        risk = judge_risk(
            hospital_emotion,
            intensity=intensity,
            medium_threshold=self.config.alerts.medium_threshold,
            high_threshold=self.config.alerts.high_threshold,
            warning_emotions=self.config.alerts.warning_emotions,
        )
        event = EmotionEvent(
            timestamp=now_iso(),
            location=location,
            person_id=person_id,
            raw_emotion=raw_emotion,
            hospital_emotion=hospital_emotion,
            confidence=round(confidence, 4),
            intensity=intensity,
            risk_level=risk.risk_level,
            alert_sent=risk.should_alert,
            message=f"{location} {person_id}: {hospital_emotion}({raw_emotion}) intensity={intensity}, risk={risk.risk_level}",
        )
        if persist:
            self.dispatcher.dispatch(event)
            self.event_queue.put(event)
        else:
            self.store.insert_event(event)
            self.event_queue.put(event)

        return {
            "raw_emotion": raw_emotion,
            "hospital_emotion": hospital_emotion,
            "confidence": confidence,
            "intensity": intensity,
            "risk_level": risk.risk_level,
            "event": event,
        }

    def _draw_overlays(self, frame, results: list[dict[str, object]]):
        for result in results:
            box = result.get("box")
            if not box:
                continue
            x, y, w, h = box
            risk_level = str(result["risk_level"])
            color_hex = RISK_COLORS.get(risk_level, "#22c55e")
            color = tuple(int(color_hex[index : index + 2], 16) for index in (5, 3, 1))
            label = f"{result['hospital_emotion']} {result['intensity']} {risk_level}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(frame, (x, max(0, y - 30)), (x + min(260, w + 120), y), color, -1)
            cv2.putText(frame, label, (x + 8, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        return frame

    def _frame_to_pil(self, frame) -> Image.Image:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((850, 540), Image.Resampling.LANCZOS)
        return image

    def _push_frame(self, image: Image.Image) -> None:
        try:
            if self.frame_queue.full():
                self.frame_queue.get_nowait()
            self.frame_queue.put_nowait(image.copy())
        except queue.Full:
            pass

    def _poll_ui_queues(self) -> None:
        try:
            while True:
                image = self.frame_queue.get_nowait()
                self.current_photo = ImageTk.PhotoImage(image)
                self.video_label.configure(image=self.current_photo, text="")
        except queue.Empty:
            pass

        updated = False
        try:
            while True:
                event = self.event_queue.get_nowait()
                self._update_current_event(event)
                updated = True
        except queue.Empty:
            pass
        if updated:
            self._refresh_history()

        self.root.after(40, self._poll_ui_queues)

    def _update_current_event(self, event: EmotionEvent) -> None:
        self.emotion_var.set(event.hospital_emotion)
        self.raw_emotion_var.set(event.raw_emotion)
        self.confidence_var.set(f"{event.confidence:.1%}")
        self.intensity_var.set(str(event.intensity))
        self.risk_var.set(event.risk_level.upper())
        self.message_var.set(event.message)

    def _refresh_history(self) -> None:
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        for event in self.store.recent_events(limit=30):
            self.history_tree.insert(
                "",
                "end",
                values=(
                    event.get("timestamp", ""),
                    event.get("location", ""),
                    f"{event.get('hospital_emotion', '')}/{event.get('raw_emotion', '')}",
                    event.get("intensity", ""),
                    event.get("risk_level", ""),
                    "是" if event.get("alert_sent") else "否",
                ),
            )

    def open_image(self) -> None:
        if self.predictor is None:
            self.load_model()
        if self.predictor is None:
            return
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if not path:
            return
        image_bgr = read_image_bgr(path)
        if image_bgr is None:
            messagebox.showerror("图片错误", "无法读取该图片。请确认文件不是 HEIC/损坏图片，或先另存为 jpg/png。")
            return
        faces = list(detect_faces(image_bgr, self.detector))
        if faces:
            x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
            face_image = crop_face(image_bgr, (x, y, w, h), padding=self.config.dataset.crop_padding)
            result = self._predict_image(face_image, "image_face", self.location_var.get(), persist=False)
            result["box"] = (x, y, w, h)
            display_frame = self._draw_overlays(image_bgr.copy(), [result])
        else:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            face_image = Image.fromarray(rgb)
            result = self._predict_image(face_image, "image_full", self.location_var.get(), persist=False)
            display_frame = image_bgr
        self._update_current_event(result["event"])
        self._refresh_history()
        self._push_frame(self._frame_to_pil(display_frame))

    def export_csv(self) -> None:
        output = self.store.export_csv()
        messagebox.showinfo("导出成功", f"历史记录已导出：\n{output.resolve()}")

    def close(self) -> None:
        self.stop_camera()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    HospitalEmotionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
