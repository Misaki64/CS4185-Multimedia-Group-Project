from __future__ import annotations

import tkinter as tk
from tkinter import filedialog
import customtkinter as ctk


WINDOW_WIDTH = 1180
WINDOW_HEIGHT = 760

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

    def __init__(self) -> None:
        super().__init__(fg_color=APP_BACKGROUND)
        self.title("CS4185 Project Visual Retrieval")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.minsize(1040, 680)

        self.search_mode = tk.StringVar(value="Deep Learning CNN")
        self.database_path = tk.StringVar(value="D:/temp/db_images")
        self.threshold = tk.DoubleVar(value=0.72)
        self.threshold_text = tk.StringVar(value="0.72")
        self.query_path = tk.StringVar(value="")

        self._build_layout()

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=330)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()

        controls = ctk.CTkFrame(
            self,
            width=330,
            corner_radius=10,
            fg_color=PANEL_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        controls.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(0, 16))
        controls.grid_columnconfigure(0, weight=1)

        results = ctk.CTkFrame(
            self,
            corner_radius=10,
            fg_color=PANEL_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        results.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(0, 16))
        results.grid_columnconfigure(0, weight=1)
        results.grid_rowconfigure(2, weight=1)

        self._build_search_setup(controls)
        self._build_query_panel(controls)
        self._build_threshold_panel(controls)
        self._build_results_panel(results)

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=14)
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="CS4185 Project Visual Retrieval",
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

        ctk.CTkSegmentedButton(
            section,
            values=["Traditional CV", "Deep Learning CNN"],
            variable=self.search_mode,
            selected_color=PRIMARY_BLUE,
            selected_hover_color=PRIMARY_HOVER,
            unselected_color=SECONDARY_BLUE,
        ).grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))

        database = ctk.CTkFrame(section, fg_color=PANEL_BACKGROUND, corner_radius=6)
        database.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))
        database.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            database,
            text="Database Size: 1,000 Images",
            anchor="w",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 6))

        ctk.CTkEntry(
            database,
            textvariable=self.database_path,
            state="disabled",
            fg_color=IMAGE_BACKGROUND,
            border_color=BORDER_COLOR,
        ).grid(row=1, column=0, sticky="ew", padx=(10, 6), pady=(0, 8))
        ctk.CTkButton(
            database,
            text="BROWSE",
            width=78,
            fg_color=SECONDARY_BLUE,
            hover_color=BORDER_COLOR,
            text_color=("#1E3A5F", "#DCE8FF"),
            command=self._choose_database_directory,
        ).grid(row=1, column=1, padx=(0, 10), pady=(0, 8))

        ctk.CTkButton(
            database,
            text="PREPARE / UPDATE DB",
            fg_color=PRIMARY_BLUE,
            hover_color=PRIMARY_HOVER,
        ).grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))

    def _build_query_panel(self, parent: ctk.CTkFrame) -> None:
        section = self._section_frame(parent)
        section.grid(row=1, column=0, sticky="ew", padx=12, pady=6)
        section.grid_columnconfigure(0, weight=1)
        self._section_title(section, "Query Image")

        self.query_preview = self._image_placeholder(section, "QUERY IMAGE", height=132)
        self.query_preview.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))

        ctk.CTkButton(
            section,
            text="UPLOAD IMAGE",
            fg_color=SECONDARY_BLUE,
            hover_color=BORDER_COLOR,
            text_color=("#1E3A5F", "#DCE8FF"),
            command=self._choose_query_image,
        ).grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))

    def _build_threshold_panel(self, parent: ctk.CTkFrame) -> None:
        section = self._section_frame(parent)
        section.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 12))
        section.grid_columnconfigure(0, weight=1)
        self._section_title(section, "Similarity Threshold")

        threshold_row = ctk.CTkFrame(section, fg_color="transparent")
        threshold_row.grid(row=1, column=0, sticky="ew", padx=14)
        threshold_row.grid_columnconfigure(0, weight=1)

        ctk.CTkSlider(
            threshold_row,
            from_=0.0,
            to=1.0,
            number_of_steps=100,
            variable=self.threshold,
            command=self._update_threshold_text,
            progress_color=PRIMARY_BLUE,
            button_color=PRIMARY_BLUE,
            button_hover_color=PRIMARY_HOVER,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 10))
        ctk.CTkEntry(
            threshold_row,
            textvariable=self.threshold_text,
            width=58,
            justify="center",
            fg_color=IMAGE_BACKGROUND,
            border_color=BORDER_COLOR,
        ).grid(row=0, column=1)

        scale_labels = ctk.CTkFrame(section, fg_color="transparent")
        scale_labels.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 10))
        for column, value in enumerate(("0.00", "0.25", "0.50", "0.75", "1.00")):
            scale_labels.grid_columnconfigure(column, weight=1)
            ctk.CTkLabel(
                scale_labels,
                text=value,
                text_color=MUTED_TEXT,
                font=ctk.CTkFont(size=11),
            ).grid(row=0, column=column)

        ctk.CTkButton(
            section,
            text="START SEARCH",
            height=36,
            fg_color=PRIMARY_BLUE,
            hover_color=PRIMARY_HOVER,
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=3, column=0, sticky="ew", padx=14)
        ctk.CTkButton(
            section,
            text="EXPORT RESULTS",
            fg_color="transparent",
            hover_color=SECONDARY_BLUE,
            border_width=1,
            border_color=PRIMARY_BLUE,
            text_color=("#1D4ED8", "#93C5FD"),
        ).grid(row=4, column=0, sticky="ew", padx=14, pady=(8, 14))

    def _build_results_panel(self, parent: ctk.CTkFrame) -> None:
        heading = ctk.CTkFrame(parent, fg_color="transparent")
        heading.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))
        heading.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            heading,
            text="SEARCH RESULTS",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            heading,
            text="36 matches found in 0.42 sec",
            text_color=MUTED_TEXT,
        ).grid(row=0, column=1, sticky="e")

        best = self._section_frame(parent)
        best.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))
        best.grid_columnconfigure(1, weight=1)

        best_preview = self._image_placeholder(best, "BEST MATCH IMAGE", height=145)
        best_preview.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        best_preview.configure(width=260)

        details = ctk.CTkFrame(best, fg_color="transparent")
        details.grid(row=0, column=1, sticky="nw", padx=(4, 12), pady=14)
        ctk.CTkLabel(
            details,
            text="BEST MATCH",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=PRIMARY_BLUE,
        ).pack(anchor="w")
        ctk.CTkLabel(
            details,
            text="image_023.jpg",
            font=ctk.CTkFont(size=17, weight="bold"),
        ).pack(anchor="w", pady=(3, 0))
        ctk.CTkLabel(details, text="Score: 0.94").pack(anchor="w", pady=(7, 7))
        ctk.CTkLabel(details, text="Size: 1920 x 1440", text_color=MUTED_TEXT).pack(anchor="w")
        ctk.CTkLabel(details, text="Taken: 2023-10-15 14:20:32", text_color=MUTED_TEXT).pack(anchor="w")
        ctk.CTkLabel(details, text="Category: Architecture, Academic Bldg", text_color=MUTED_TEXT).pack(anchor="w")

        result_grid = ctk.CTkFrame(parent, fg_color="transparent")
        result_grid.grid(row=2, column=0, sticky="nsew", padx=12)
        for column in range(3):
            result_grid.grid_columnconfigure(column, weight=1, uniform="result")
        for row in range(2):
            result_grid.grid_rowconfigure(row, weight=1, uniform="result")

        samples = (
            ("image_087.jpg", "0.91"),
            ("image_156.jpg", "0.89"),
            ("image_203.jpg", "N"),
            ("image_331.jpg", "0.84"),
            ("image_418.jpg", "0.82"),
            ("image_521.jpg", "0.80"),
        )
        for index, (filename, score) in enumerate(samples):
            self._build_result_card(
                result_grid,
                row=index // 3,
                column=index % 3,
                filename=filename,
                score=score,
            )

        pagination = ctk.CTkFrame(parent, fg_color="transparent")
        pagination.grid(row=3, column=0, pady=12)
        ctk.CTkButton(
            pagination,
            text="PREVIOUS",
            width=100,
            fg_color=SECONDARY_BLUE,
            hover_color=BORDER_COLOR,
            text_color=("#1E3A5F", "#DCE8FF"),
        ).pack(side="left")
        ctk.CTkLabel(pagination, text="Page 1 / 6").pack(side="left", padx=14)
        ctk.CTkButton(
            pagination,
            text="NEXT",
            width=100,
            fg_color=PRIMARY_BLUE,
            hover_color=PRIMARY_HOVER,
        ).pack(side="left")

    def _build_result_card(
        self,
        parent: ctk.CTkFrame,
        *,
        row: int,
        column: int,
        filename: str,
        score: str,
    ) -> None:
        card = self._section_frame(parent)
        card.grid(row=row, column=column, sticky="nsew", padx=4, pady=4)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=1)

        preview = self._image_placeholder(card, "RESULT IMAGE", height=96)
        preview.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=7, pady=(7, 4))
        ctk.CTkLabel(card, text=filename, anchor="w").grid(
            row=1, column=0, sticky="w", padx=(8, 2), pady=(0, 7)
        )
        ctk.CTkLabel(
            card,
            text=f"Score: {score}",
            anchor="e",
            text_color=PRIMARY_BLUE,
        ).grid(row=1, column=1, sticky="e", padx=(2, 8), pady=(0, 7))

    @staticmethod
    def _image_placeholder(
        parent: ctk.CTkFrame,
        text: str,
        *,
        height: int,
    ) -> ctk.CTkFrame:
        placeholder = ctk.CTkFrame(
            parent,
            height=height,
            corner_radius=6,
            fg_color=IMAGE_BACKGROUND,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        placeholder.grid_propagate(False)
        placeholder.grid_columnconfigure(0, weight=1)
        placeholder.grid_rowconfigure(0, weight=1)
        ctk.CTkLabel(
            placeholder,
            text=text,
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=0)
        return placeholder

    def _toggle_appearance(self) -> None:
        dark_mode = bool(self.appearance_switch.get())
        ctk.set_appearance_mode("Dark" if dark_mode else "Light")
        self.appearance_switch.configure(text="Dark Mode" if dark_mode else "Light Mode")

    def _choose_database_directory(self) -> None:
        path = filedialog.askdirectory(
            title="Select Database Directory",
            initialdir=self.database_path.get() or None,
        )
        if path:
            self.database_path.set(path.replace("\\", "/"))

    def _choose_query_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Upload Query Image",
            filetypes=(
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*"),
            ),
        )
        if not path:
            return
        self.query_path.set(path)
        filename = path.replace("\\", "/").rsplit("/", 1)[-1]
        for child in self.query_preview.winfo_children():
            if isinstance(child, ctk.CTkLabel):
                child.configure(text=filename)

    def _update_threshold_text(self, raw_value: float) -> None:
        self.threshold_text.set(f"{float(raw_value):.2f}")


def main() -> None:
    app = RetrievalUI()
    app.mainloop()


if __name__ == "__main__":
    main()
