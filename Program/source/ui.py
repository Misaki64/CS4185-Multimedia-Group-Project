"""CustomTkinter desktop interface for the visual retrieval system."""

from __future__ import annotations

import math
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk

try:
    from PIL import Image, ImageOps
except ImportError:  # The UI can still report the missing preview dependency.
    Image = None
    ImageOps = None

from project_paths import DEFAULT_DATABASE_DIRECTORY
from ui_adapter import (
    DatabaseView,
    ResultView,
    RetrievalSession,
    SearchView,
    core_mode,
    default_threshold,
)


WINDOW_WIDTH = 1180
WINDOW_HEIGHT = 760
RESULTS_PER_PAGE = 6

APP_BACKGROUND = ("#E8EDF3", "#111827")
PANEL_BACKGROUND = ("#F7F9FC", "#1F2937")
CARD_BACKGROUND = ("#FFFFFF", "#273449")
IMAGE_BACKGROUND = ("#DCE5EF", "#172033")
BORDER_COLOR = ("#C4CFDC", "#3C4A60")
MUTED_TEXT = ("#5F6B7A", "#AAB6C5")
PRIMARY_BLUE = ("#2563EB", "#3B82F6")
PRIMARY_HOVER = ("#1D4ED8", "#2563EB")
SECONDARY_BLUE = ("#DCE8FF", "#243B63")


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class RetrievalUI(ctk.CTk):
    """Present the retrieval workflow and delegate work to RetrievalSession."""

    def __init__(self, session: RetrievalSession | None = None) -> None:
        super().__init__(fg_color=APP_BACKGROUND)
        self.session = session or RetrievalSession()
        self._completion_queue: Queue[
            tuple[Callable[[Any], None], Any, Exception | None]
        ] = Queue()
        self._closing = False
        self._busy = False

        self.title("CS4185 Project Visual Retrieval")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.minsize(1040, 680)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.search_mode = tk.StringVar(value="Deep Learning CNN")
        self.database_path = tk.StringVar(value=str(DEFAULT_DATABASE_DIRECTORY))
        self.database_size_text = tk.StringVar(value="Database Size: Not loaded")
        initial_threshold = default_threshold("cnn")
        self.threshold = tk.DoubleVar(value=initial_threshold)
        self.threshold_text = tk.StringVar(value=f"{initial_threshold:.3f}")
        self.query_path = tk.StringVar(value="")
        self.status_text = tk.StringVar(value="Select a database directory and update it.")

        self.current_search_view: SearchView | None = None
        self.current_results: tuple[ResultView, ...] = ()
        self.current_page = 0
        self.query_image_ref: ctk.CTkImage | None = None
        self.best_match_image_ref: ctk.CTkImage | None = None
        self.result_image_refs: list[ctk.CTkImage] = []
        self._copy_source: ctk.CTkBaseClass | None = None
        self.copy_menu = tk.Menu(self, tearoff=False)
        self.copy_menu.add_command(label="Copy", command=self._copy_selected_widget_text)

        self._build_layout()
        self.show_empty_results()
        self._refresh_control_states()
        self._register_copyable_widgets(self)
        self.after(50, self._poll_background_tasks)

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=330)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()

        self.controls_sidebar = ctk.CTkScrollableFrame(
            self,
            width=330,
            corner_radius=10,
            fg_color=PANEL_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR,
            scrollbar_button_color=BORDER_COLOR,
            scrollbar_button_hover_color=PRIMARY_BLUE,
        )
        self.controls_sidebar.grid(
            row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 16)
        )
        self.controls_sidebar.grid_columnconfigure(0, weight=1)

        results = ctk.CTkFrame(
            self,
            corner_radius=10,
            fg_color=PANEL_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        results.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 16))
        results.grid_columnconfigure(0, weight=1)
        results.grid_rowconfigure(1, weight=1)

        self._build_search_setup(self.controls_sidebar)
        self._build_status_panel(self.controls_sidebar)
        self._build_query_panel(self.controls_sidebar)
        self._build_threshold_panel(self.controls_sidebar)
        self._build_results_panel(results)

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=14)
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="CS4185 Visual Retrieval System",
            font=ctk.CTkFont(size=24, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.appearance_switch = ctk.CTkSwitch(
            header,
            text="Dark Mode",
            command=self._toggle_appearance,
            progress_color=PRIMARY_BLUE,
        )
        self.appearance_switch.grid(row=0, column=1, sticky="e")
        self.appearance_switch.select()

    def _section_frame(self, parent: ctk.CTkFrame) -> ctk.CTkFrame:
        return ctk.CTkFrame(
            parent,
            corner_radius=8,
            fg_color=CARD_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR,
        )

    @staticmethod
    def _section_title(parent: ctk.CTkFrame, text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(size=16, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, columnspan=3, sticky="ew", padx=14, pady=(12, 8))

    def _build_search_setup(self, parent: ctk.CTkFrame) -> None:
        section = self._section_frame(parent)
        section.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        section.grid_columnconfigure(0, weight=1)
        self._section_title(section, "Search Setup")

        self.mode_selector = ctk.CTkSegmentedButton(
            section,
            values=["Traditional CV", "Deep Learning CNN"],
            variable=self.search_mode,
            command=self._on_mode_changed,
            selected_color=PRIMARY_BLUE,
            selected_hover_color=PRIMARY_HOVER,
            unselected_color=SECONDARY_BLUE,
        )
        self.mode_selector.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))

        database = ctk.CTkFrame(section, fg_color=PANEL_BACKGROUND, corner_radius=6)
        database.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))
        database.grid_columnconfigure(0, weight=1)
        self.database_size_label = ctk.CTkLabel(
            database,
            textvariable=self.database_size_text,
            anchor="w",
            font=ctk.CTkFont(weight="bold"),
        )
        self.database_size_label.grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 6)
        )
        self.database_path_entry = ctk.CTkEntry(
            database,
            textvariable=self.database_path,
            state="disabled",
            fg_color=IMAGE_BACKGROUND,
            border_color=BORDER_COLOR,
        )
        self.database_path_entry.grid(
            row=1, column=0, sticky="ew", padx=(10, 6), pady=(0, 8)
        )
        self.database_browse_button = ctk.CTkButton(
            database,
            text="BROWSE",
            width=78,
            fg_color=SECONDARY_BLUE,
            hover_color=BORDER_COLOR,
            text_color=("#1E3A5F", "#DCE8FF"),
            command=self._choose_database_directory,
        )
        self.database_browse_button.grid(row=1, column=1, padx=(0, 10), pady=(0, 8))
        self.database_update_button = ctk.CTkButton(
            database,
            text="PREPARE / UPDATE",
            fg_color=PRIMARY_BLUE,
            hover_color=PRIMARY_HOVER,
            command=self._on_update_database,
        )
        self.database_update_button.grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10)
        )

    def _build_query_panel(self, parent: ctk.CTkFrame) -> None:
        section = self._section_frame(parent)
        section.grid(row=2, column=0, sticky="ew", padx=12, pady=6)
        section.grid_columnconfigure(0, weight=1)
        self._section_title(section, "Query Image")
        self.query_preview, self.query_preview_label = self._image_placeholder(
            section, "QUERY IMAGE", height=132
        )
        self.query_preview.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))
        self.query_upload_button = ctk.CTkButton(
            section,
            text="UPLOAD IMAGE",
            fg_color=SECONDARY_BLUE,
            hover_color=BORDER_COLOR,
            text_color=("#1E3A5F", "#DCE8FF"),
            command=self._choose_query_image,
        )
        self.query_upload_button.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))

    def _build_threshold_panel(self, parent: ctk.CTkFrame) -> None:
        section = self._section_frame(parent)
        section.grid(row=3, column=0, sticky="ew", padx=12, pady=(6, 12))
        section.grid_columnconfigure(0, weight=1)
        self._section_title(section, "Similarity Threshold")

        threshold_row = ctk.CTkFrame(section, fg_color="transparent")
        threshold_row.grid(row=1, column=0, sticky="ew", padx=14)
        threshold_row.grid_columnconfigure(0, weight=1)
        self.threshold_slider = ctk.CTkSlider(
            threshold_row,
            from_=0.0,
            to=1.0,
            number_of_steps=1000,
            variable=self.threshold,
            command=self._update_threshold_text,
            progress_color=PRIMARY_BLUE,
            button_color=PRIMARY_BLUE,
            button_hover_color=PRIMARY_HOVER
        )
        self.threshold_slider.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.threshold_entry = ctk.CTkEntry(
            threshold_row,
            textvariable=self.threshold_text,
            width=64,
            justify="center",
            fg_color=IMAGE_BACKGROUND,
            border_color=BORDER_COLOR
        )
        self.threshold_entry.grid(row=0, column=1)
        self.threshold_entry.bind("<Return>", self._commit_threshold_entry)
        self.threshold_entry.bind("<FocusOut>", self._commit_threshold_entry)

        scale_labels = ctk.CTkFrame(
            threshold_row,
            height=18,
            fg_color="transparent"
        )
        scale_labels.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=(0, 10),
            pady=(4, 10)
        )
        scale_labels.grid_propagate(False)
        slider_end_inset = float(self.threshold_slider.cget("height")) / 2
        for value, position in zip(
            ("0.00", "0.25", "0.50", "0.75", "1.00"),
            (0.0, 0.25, 0.5, 0.75, 1.0)
        ):
            label = ctk.CTkLabel(
                scale_labels,
                text=value,
                text_color=MUTED_TEXT,
                font=ctk.CTkFont(size=11)
            )
            label.place(
                relx=position,
                rely=0.5,
                x=slider_end_inset * (1 - 2 * position),
                anchor="center"
            )

        self.search_button = ctk.CTkButton(
            section,
            text="START SEARCH",
            height=36,
            fg_color=PRIMARY_BLUE,
            hover_color=PRIMARY_HOVER,
            font=ctk.CTkFont(weight="bold"),
            command=self._on_start_search
        )
        self.search_button.grid(row=3, column=0, sticky="ew", padx=14)
        self.export_button = ctk.CTkButton(
            section,
            text="EXPORT RESULTS",
            fg_color="transparent",
            hover_color=SECONDARY_BLUE,
            border_width=1,
            border_color=PRIMARY_BLUE,
            text_color=("#1D4ED8", "#93C5FD"),
            command=self._on_export_results
        )
        self.export_button.grid(row=4, column=0, sticky="ew", padx=14, pady=(8, 14))

    def _build_status_panel(self, parent: ctk.CTkFrame) -> None:
        self.status_panel = self._section_frame(parent)
        self.status_panel.grid(row=1, column=0, sticky="ew", padx=12, pady=6)
        self.status_panel.grid_columnconfigure(0, weight=1)
        self._section_title(self.status_panel, "Status")
        self.status_label = ctk.CTkLabel(
            self.status_panel,
            textvariable=self.status_text,
            anchor="w",
            justify="left",
            wraplength=270,
            text_color=MUTED_TEXT,
        )
        self.status_label.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))
        self.progress_bar = ctk.CTkProgressBar(
            self.status_panel,
            mode="indeterminate",
            progress_color=PRIMARY_BLUE,
        )
        self.progress_bar.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))
        self.progress_bar.set(0)
        self.status_panel.grid_remove()

    def _build_results_panel(self, parent: ctk.CTkFrame) -> None:
        heading = ctk.CTkFrame(parent, fg_color="transparent")
        heading.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))
        heading.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            heading,
            text="SEARCH RESULTS",
            font=ctk.CTkFont(size=18, weight="bold")
        ).grid(row=0, column=0, sticky="w")
        self.results_summary = ctk.CTkLabel(
            heading,
            text="results: 0 matches",
            text_color=MUTED_TEXT
        )
        self.results_summary.grid(row=0, column=1, sticky="e")
        self.results_content = ctk.CTkFrame(parent, fg_color="transparent")
        self.results_content.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.results_content.grid_columnconfigure(0, weight=1)
        self.results_content.grid_rowconfigure(0, weight=1)

    def show_empty_results(self, message: str = "NO IMAGE MATCH") -> None:
        self._clear_results_content()
        self.results_summary.configure(text="results: 0 matches")
        self.current_search_view = None
        self.current_results = ()
        self.current_page = 0
        self.results_content.grid_columnconfigure(0, weight=1)
        self.results_content.grid_rowconfigure(0, weight=1)
        ctk.CTkLabel(
            self.results_content,
            text=message,
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0)

    def display_results(self, search_view: SearchView) -> None:
        if not search_view.matches:
            self.show_empty_results()
            return

        self._clear_results_content()
        self.current_search_view = search_view
        self.current_results = search_view.matches
        self.current_page = 0
        self.results_summary.configure(
            text=(
                f"results: {len(search_view.matches)} matches   "
                f"time taken: {search_view.search_seconds:.2f} sec"
            )
        )
        self.results_content.grid_columnconfigure(0, weight=1)
        self.results_content.grid_rowconfigure(1, weight=1)
        self._build_best_match(search_view)

        self.result_grid = ctk.CTkFrame(self.results_content, fg_color="transparent")
        self.result_grid.grid(row=1, column=0, sticky="nsew")
        for column in range(3):
            self.result_grid.grid_columnconfigure(column, weight=1, uniform="result")
        for row in range(2):
            self.result_grid.grid_rowconfigure(row, weight=1, uniform="result")

        pagination = ctk.CTkFrame(self.results_content, fg_color="transparent")
        pagination.grid(row=2, column=0, pady=(10, 0))
        self.previous_button = ctk.CTkButton(
            pagination,
            text="PREVIOUS",
            width=100,
            fg_color=SECONDARY_BLUE,
            hover_color=BORDER_COLOR,
            text_color=("#1E3A5F", "#DCE8FF"),
            command=self._previous_page
        )
        self.previous_button.pack(side="left")
        self.page_label = ctk.CTkLabel(pagination, text="Page 1 / 1")
        self.page_label.pack(side="left", padx=14)
        self.next_button = ctk.CTkButton(
            pagination,
            text="NEXT",
            width=100,
            fg_color=PRIMARY_BLUE,
            hover_color=PRIMARY_HOVER,
            command=self._next_page
        )
        self.next_button.pack(side="left")
        self._render_current_page()
        self._register_copyable_widgets(self.results_content)

    def _build_best_match(self, search_view: SearchView) -> None:
        best = search_view.best_match or search_view.matches[0]
        frame = self._section_frame(self.results_content)
        frame.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 10))
        frame.grid_columnconfigure(1, weight=1)
        preview, preview_label = self._image_placeholder(frame, "BEST MATCH IMAGE", height=145)
        preview.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        preview.configure(width=260)
        self.best_match_image_ref = self._load_ctk_image(best.path, (250, 135))
        if self.best_match_image_ref is not None:
            preview_label.configure(text="", image=self.best_match_image_ref)

        details = ctk.CTkFrame(frame, fg_color="transparent")
        details.grid(row=0, column=1, sticky="nw", padx=(4, 12), pady=14)
        ctk.CTkLabel(
            details,
            text="BEST MATCH",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=PRIMARY_BLUE
        ).pack(anchor="w")
        ctk.CTkLabel(
            details,
            text=best.image_id,
            font=ctk.CTkFont(size=17, weight="bold"),
        ).pack(anchor="w", pady=(3, 0))
        ctk.CTkLabel(details, text=f"Score: {best.score:.4f}").pack(anchor="w", pady=(7, 0))
        ctk.CTkLabel(details, text=f"Category: {best.label}", text_color=MUTED_TEXT).pack(anchor="w")
        ctk.CTkLabel(
            details,
            text=f"Mode: {(self.session.last_mode or '').upper()}   Threshold: {search_view.threshold:.3f}",
            text_color=MUTED_TEXT
        ).pack(anchor="w")
        if search_view.precision is None:
            evaluation_text = "Evaluation: N/A"
        else:
            top1 = "YES" if search_view.top1_correct else "NO"
            evaluation_text = (
                f"Precision: {search_view.precision * 100:.2f}%   "
                f"Recall: {search_view.recall * 100:.2f}%"
            )
        ctk.CTkLabel(details, text=evaluation_text, text_color=MUTED_TEXT).pack(anchor="w", pady=(5, 0))

    def _render_current_page(self) -> None:
        for child in self.result_grid.winfo_children():
            child.destroy()
        self.result_image_refs = []
        total_pages = max(1, math.ceil(len(self.current_results) / RESULTS_PER_PAGE))
        self.current_page = min(max(self.current_page, 0), total_pages - 1)
        start = self.current_page * RESULTS_PER_PAGE
        page_items = self.current_results[start : start + RESULTS_PER_PAGE]
        for index, item in enumerate(page_items):
            self._build_result_card(
                self.result_grid,
                row=index // 3,
                column=index % 3,
                rank=start + index + 1,
                item=item
            )
        self.page_label.configure(text=f"Page {self.current_page + 1} / {total_pages}")
        self.previous_button.configure(state="normal" if self.current_page > 0 else "disabled")
        self.next_button.configure(state="normal" if self.current_page + 1 < total_pages else "disabled")
        self._register_copyable_widgets(self.result_grid)

    def _build_result_card(
        self,
        parent: ctk.CTkFrame,
        *,
        row: int,
        column: int,
        rank: int,
        item: ResultView
    ) -> None:
        card = self._section_frame(parent)
        card.grid(row=row, column=column, sticky="nsew", padx=4, pady=4)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=1)
        preview, preview_label = self._image_placeholder(card, "RESULT IMAGE", height=96)
        preview.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=7, pady=(7, 4))
        image_ref = self._load_ctk_image(item.path, (190, 88))
        if image_ref is not None:
            self.result_image_refs.append(image_ref)
            preview_label.configure(text="", image=image_ref)
        ctk.CTkLabel(card, text=f"{rank}. {item.image_id}", anchor="w").grid(
            row=1, column=0, sticky="w", padx=(8, 2)
        )
        ctk.CTkLabel(
            card,
            text=f"Score: {item.score:.4f}",
            anchor="e",
            text_color=PRIMARY_BLUE
        ).grid(row=1, column=1, sticky="e", padx=(2, 8))
        ctk.CTkLabel(card, text=item.label, anchor="w", text_color=MUTED_TEXT).grid(
            row=2, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 7)
        )

    @staticmethod
    def _image_placeholder(
        parent: ctk.CTkFrame,
        text: str,
        *,
        height: int
    ) -> tuple[ctk.CTkFrame, ctk.CTkLabel]:
        placeholder = ctk.CTkFrame(
            parent,
            height=height,
            corner_radius=6,
            fg_color=IMAGE_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR
        )
        placeholder.grid_propagate(False)
        placeholder.grid_columnconfigure(0, weight=1)
        placeholder.grid_rowconfigure(0, weight=1)
        label = ctk.CTkLabel(
            placeholder,
            text=text,
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=12, weight="bold")
        )
        label.grid(row=0, column=0)
        return placeholder, label

    @staticmethod
    def _load_ctk_image(path: Path, size: tuple[int, int]) -> ctk.CTkImage | None:
        if Image is None or ImageOps is None:
            return None
        try:
            with Image.open(path) as source:
                image = ImageOps.contain(source.convert("RGB"), size)
                image.load()
        except (OSError, ValueError):
            return None
        return ctk.CTkImage(light_image=image, dark_image=image, size=image.size)

    def _choose_database_directory(self) -> None:
        path = filedialog.askdirectory(
            title="Select Database Directory",
            initialdir=self.database_path.get() or None
        )
        if not path:
            return
        try:
            selected = self.session.select_database(path)
        except Exception as exc:
            self._show_error(exc)
            return
        self.database_path.set(selected.as_posix())
        self.database_size_text.set("Database Size: Not loaded")
        self.status_text.set("Database selected. Click PREPARE/UPDATE to prepare it.")
        self._show_status_panel()
        self.show_empty_results("NO IMAGE MATCH")
        self._refresh_control_states()

    def _on_update_database(self) -> None:
        self._show_status_panel()
        try:
            if self.session.database_directory is None:
                self.session.select_database(self.database_path.get())
            mode = self._current_core_mode()
        except Exception as exc:
            self._show_error(exc)
            return
        mode_name = mode.upper()
        self._run_background(
            lambda: self.session.prepare_database(mode),
            self._database_prepared,
            f"Preparing {mode_name} database features..."
        )

    def _database_prepared(self, view: DatabaseView) -> None:
        self.database_size_text.set(f"Database Size: {view.image_count:,} Images")
        cache_text = "cache hit" if view.cache_hit else "feature index rebuilt"
        self.status_text.set(f"{view.mode.upper()} database ready: {cache_text}.")
        self.show_empty_results("NO IMAGE MATCH")

    def _choose_query_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Upload Query Image",
            filetypes=(
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            )
        )
        if not path:
            return
        try:
            selected = self.session.select_query(path)
        except Exception as exc:
            self._show_error(exc)
            return
        self.query_path.set(selected.as_posix())
        self.query_image_ref = self._load_ctk_image(selected, (270, 122))
        if self.query_image_ref is None:
            self.query_preview_label.configure(text=selected.name, image=None)
            if Image is None:
                self.status_text.set("Query loaded. Install Pillow to display previews.")
            else:
                self.status_text.set("Query loaded, but its preview could not be displayed.")
        else:
            self.query_preview_label.configure(text="", image=self.query_image_ref)
            self.status_text.set(f"Query loaded: {selected.name}")
        self.show_empty_results("NO IMAGE MATCH")
        self._refresh_control_states()

    def _on_mode_changed(self, selected: str) -> None:
        self.search_mode.set(selected)
        mode = self._current_core_mode()
        value = default_threshold(mode)
        self.threshold.set(value)
        self.threshold_text.set(f"{value:.3f}")
        self.session.reset_results()
        self.show_empty_results("NO IMAGE MATCH")
        if self.session.is_mode_prepared(mode):
            self.status_text.set(f"{mode.upper()} database index is ready.")
        else:
            self.status_text.set(f"Click PREPARE/UPDATE to prepare the database for {mode.upper()} mode.")
        self._refresh_control_states()

    def _update_threshold_text(self, raw_value: float) -> None:
        value = float(raw_value)
        self.threshold_text.set(f"{value:.3f}")

    def _commit_threshold_entry(self, _event: Any = None) -> bool:
        raw = self.threshold_text.get().strip()
        try:
            value = float(raw)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError
        except ValueError:
            current = float(self.threshold.get())
            self.threshold_text.set(f"{current:.3f}")
            self.status_text.set("Similarity threshold must be between 0.00 and 1.00.")
            return False
        self.threshold.set(value)
        self.threshold_text.set(f"{value:.3f}")
        self._refresh_control_states()
        return True

    def _on_start_search(self) -> None:
        if not self._commit_threshold_entry():
            return
        mode = self._current_core_mode()
        threshold = float(self.threshold.get())
        self._run_background(
            lambda: self.session.search(mode, threshold),
            self._search_completed,
            f"Searching with {mode.upper()} features..."
        )

    def _search_completed(self, view: SearchView) -> None:
        if view.matches:
            self.display_results(view)
            self.status_text.set(f"Search completed: {len(view.matches)} matches found.")
        else:
            self.show_empty_results("NO IMAGE MATCH")
            self.status_text.set("Search completed: no image passed the threshold.")

    def _on_export_results(self) -> None:
        parent = filedialog.askdirectory(title="Select Export Parent Directory")
        if not parent:
            return
        self._run_background(
            lambda: self.session.export(parent),
            self._export_completed,
            "Exporting search results..."
        )

    def _export_completed(self, output: Path) -> None:
        count = len(self.session.last_response.matches) if self.session.last_response else 0
        self.status_text.set(f"Export completed: {count} images saved to {output}.")
        messagebox.showinfo(
            "Export Completed",
            f"Exported {count} images.\n\nOutput: {output}\nManifest: {output / 'results.json'}",
            parent=self
        )

    def _previous_page(self) -> None:
        if self.current_page > 0:
            self.current_page -= 1
            self._render_current_page()

    def _next_page(self) -> None:
        total_pages = max(1, math.ceil(len(self.current_results) / RESULTS_PER_PAGE))
        if self.current_page + 1 < total_pages:
            self.current_page += 1
            self._render_current_page()

    def _run_background(
        self,
        task: Callable[[], Any],
        on_success: Callable[[Any], None],
        status_message: str
    ) -> None:
        if self._busy:
            return
        self._set_busy(True, status_message)
        Thread(
            target=self._execute_background_task,
            args=(task, on_success),
            name="retrieval-ui-worker",
            daemon=True
        ).start()

    def _execute_background_task(
        self,
        task: Callable[[], Any],
        on_success: Callable[[Any], None]
    ) -> None:
        try:
            result = task()
        except Exception as exc:
            self._completion_queue.put((on_success, None, exc))
        else:
            self._completion_queue.put((on_success, result, None))

    def _poll_background_tasks(self) -> None:
        if self._closing:
            return
        while True:
            try:
                on_success, result, error = self._completion_queue.get_nowait()
            except Empty:
                break
            self._complete_background_task(on_success, result, error)
        self.after(50, self._poll_background_tasks)

    def _complete_background_task(
        self,
        on_success: Callable[[Any], None],
        result: Any,
        error: Exception | None
    ) -> None:
        self._set_busy(False)
        if error is not None:
            self._show_error(error)
        else:
            on_success(result)
        self._refresh_control_states()

    def _set_busy(self, busy: bool, status_message: str | None = None) -> None:
        self._busy = busy
        if status_message is not None:
            self.status_text.set(status_message)
            self._show_status_panel()
        if busy:
            self.progress_bar.start()
        else:
            self.progress_bar.stop()
            self.progress_bar.set(0)
        self._refresh_control_states()

    def _refresh_control_states(self) -> None:
        common_state = "disabled" if self._busy else "normal"
        for widget in (
            self.database_browse_button,
            self.database_update_button,
            self.query_upload_button
        ):
            widget.configure(state=common_state)
        self.mode_selector.configure(state=common_state)
        self.threshold_slider.configure(state=common_state)
        self.threshold_entry.configure(state=common_state)

        mode = self._current_core_mode()
        can_search = (
            not self._busy
            and self.session.is_mode_prepared(mode)
            and self.session.query_image is not None
        )
        can_export = (
            not self._busy
            and self.session.last_response is not None
            and bool(self.session.last_response.matches)
        )
        self.search_button.configure(state="normal" if can_search else "disabled")
        self.export_button.configure(state="normal" if can_export else "disabled")

    def _clear_results_content(self) -> None:
        for child in self.results_content.winfo_children():
            child.destroy()
        self.best_match_image_ref = None
        self.result_image_refs = []

    def _current_core_mode(self) -> str:
        return core_mode(self.search_mode.get())

    def _register_copyable_widgets(self, root: Any) -> None:
        copyable_types = (
            ctk.CTkLabel,
            ctk.CTkButton,
            ctk.CTkEntry,
            ctk.CTkSwitch
        )
        for widget in root.winfo_children():
            if isinstance(widget, copyable_types) and not getattr(
                widget, "_copy_binding_registered", False
            ):
                widget.bind(
                    "<Button-3>",
                    lambda event, source=widget: self._open_copy_menu(event, source),
                    add="+"
                )
                widget.bind(
                    "<Control-c>",
                    lambda _event, source=widget: self._copy_widget_text(source),
                    add="+"
                )
                if isinstance(widget, ctk.CTkLabel):
                    widget.bind(
                        "<Button-1>",
                        lambda _event, source=widget: source.focus_set(),
                        add="+"
                    )
                widget._copy_binding_registered = True
            self._register_copyable_widgets(widget)

    def _open_copy_menu(self, event: tk.Event, source: Any) -> None:
        self._copy_source = source
        try:
            self.copy_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.copy_menu.grab_release()

    def _copy_selected_widget_text(self) -> None:
        if self._copy_source is not None:
            self._copy_widget_text(self._copy_source)

    def _copy_widget_text(self, source: Any) -> str:
        text = self._widget_text(source)
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()
        return "break"

    def _widget_text(self, widget: Any) -> str:
        if isinstance(widget, ctk.CTkEntry):
            return widget.get()
        if isinstance(widget, ctk.CTkSegmentedButton):
            return widget.get()
        try:
            variable = widget.cget("textvariable")
        except (ValueError, tk.TclError):
            variable = None
        if isinstance(variable, tk.Variable):
            return str(variable.get())
        if variable:
            try:
                return str(self.getvar(str(variable)))
            except tk.TclError:
                pass
        try:
            return str(widget.cget("text"))
        except (ValueError, tk.TclError):
            return ""

    def _toggle_appearance(self) -> None:
        dark_mode = bool(self.appearance_switch.get())
        ctk.set_appearance_mode("Dark" if dark_mode else "Light")
        self.appearance_switch.configure(text="Dark Mode" if dark_mode else "Light Mode")

    def _show_error(self, error: Exception) -> None:
        message = self._friendly_error_message(error)
        self.status_text.set(message)
        self._show_status_panel()
        messagebox.showerror("Visual Retrieval Error", message, parent=self)

    def _show_status_panel(self) -> None:
        self.status_panel.grid()

    @staticmethod
    def _friendly_error_message(error: Exception) -> str:
        if isinstance(error, ModuleNotFoundError):
            detail = str(error).strip() or f"Missing dependency: {error.name or 'required package'}."
            return f"{detail} Install the project requirements and try again."
        message = str(error).strip()
        return message or error.__class__.__name__

    def _on_close(self) -> None:
        self._closing = True
        self.destroy()


def main() -> None:
    app = RetrievalUI(session=RetrievalSession())
    app.mainloop()


if __name__ == "__main__":
    main()
