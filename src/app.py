"""Tkinter desktop application for real-time Airline Passenger Satisfaction prediction."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from src.config import BEST_MODEL_PATH, CATEGORICAL_OPTIONS, RATING_COLUMNS
from src.predict import PredictionResult, SatisfactionPredictor

SAMPLE_PRESETS: dict[str, dict[str, Any]] = {
    "satisfied_business": {
        "Age": "38",
        "Flight Distance": "1850",
        "Departure Delay in Minutes": "0",
        "Arrival Delay in Minutes": "0",
        "Gender": "Female",
        "Customer Type": "Loyal Customer",
        "Type of Travel": "Business travel",
        "Class": "Business",
        "Inflight wifi service": "5",
        "Departure/Arrival time convenient": "4",
        "Ease of Online booking": "5",
        "Gate location": "4",
        "Food and drink": "4",
        "Online boarding": "5",
        "Seat comfort": "5",
        "Inflight entertainment": "5",
        "On-board service": "5",
        "Leg room service": "5",
        "Baggage handling": "5",
        "Checkin service": "4",
        "Inflight service": "5",
        "Cleanliness": "5",
    },
    "dissatisfied_eco": {
        "Age": "26",
        "Flight Distance": "460",
        "Departure Delay in Minutes": "45",
        "Arrival Delay in Minutes": "52",
        "Gender": "Male",
        "Customer Type": "disloyal Customer",
        "Type of Travel": "Personal Travel",
        "Class": "Eco",
        "Inflight wifi service": "1",
        "Departure/Arrival time convenient": "2",
        "Ease of Online booking": "1",
        "Gate location": "2",
        "Food and drink": "2",
        "Online boarding": "1",
        "Seat comfort": "2",
        "Inflight entertainment": "2",
        "On-board service": "2",
        "Leg room service": "2",
        "Baggage handling": "3",
        "Checkin service": "2",
        "Inflight service": "2",
        "Cleanliness": "2",
    },
}


def build_payload_from_vars(field_values: dict[str, str]) -> dict[str, Any]:
    """Normalize string values collected from GUI widgets into a validation-ready dict."""
    return {key: val.strip() for key, val in field_values.items()}


class PassengerSatisfactionApp:
    """Desktop GUI integrating the trained XGBoost model with automated input validation."""

    def __init__(self, root: tk.Tk, model_path: str | None = None) -> None:
        self.root = root
        self.root.title("Airline Passenger Satisfaction Predictor (XGBoost)")
        self.root.geometry("920x740")
        self.root.minsize(840, 660)
        self.root.configure(bg="#f4f6f9")

        self.predictor = SatisfactionPredictor(model_path or BEST_MODEL_PATH)
        self.vars: dict[str, tk.StringVar] = {}

        self._configure_styles()
        self._build_layout()
        self.load_preset("satisfied_business")

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#f4f6f9")
        style.configure("Card.TLabelframe", background="#ffffff", padding=12)
        style.configure("Card.TLabelframe.Label", font=("Segoe UI", 10, "bold"), foreground="#1e3a5f")
        style.configure("Header.TLabel", font=("Segoe UI", 15, "bold"), background="#f4f6f9", foreground="#102a43")
        style.configure("Subheader.TLabel", font=("Segoe UI", 9), background="#f4f6f9", foreground="#486581")
        style.configure("Field.TLabel", font=("Segoe UI", 9), background="#ffffff", foreground="#243b53")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 7))
        style.configure("Secondary.TButton", font=("Segoe UI", 9), padding=(10, 5))

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = ttk.Frame(container)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            header_frame,
            text="Airline Passenger Satisfaction Prediction System",
            style="Header.TLabel",
        ).pack(anchor=tk.W)
        ttk.Label(
            header_frame,
            text="Powered by 5-Fold CV Tuned XGBoost Classifier | 23 Model Features | Real-Time Validation",
            style="Subheader.TLabel",
        ).pack(anchor=tk.W, pady=(2, 0))

        # Top row: Profile & Flight Details + Categorical Attributes
        top_frame = ttk.Frame(container)
        top_frame.pack(fill=tk.X, pady=(0, 10))
        top_frame.columnconfigure(0, weight=1)
        top_frame.columnconfigure(1, weight=1)

        numeric_card = ttk.LabelFrame(top_frame, text="1. Passenger & Flight Metrics", style="Card.TLabelframe")
        numeric_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        numeric_fields = [
            ("Age", "Age (1 - 120 years)"),
            ("Flight Distance", "Flight Distance (km)"),
            ("Departure Delay in Minutes", "Departure Delay (min)"),
            ("Arrival Delay in Minutes", "Arrival Delay (min)"),
        ]
        for idx, (key, label) in enumerate(numeric_fields):
            ttk.Label(numeric_card, text=label, style="Field.TLabel").grid(
                row=idx, column=0, sticky="w", pady=4, padx=(0, 10)
            )
            var = tk.StringVar()
            self.vars[key] = var
            ttk.Entry(numeric_card, textvariable=var, width=18).grid(row=idx, column=1, sticky="ew", pady=4)
        numeric_card.columnconfigure(1, weight=1)

        cat_card = ttk.LabelFrame(top_frame, text="2. Passenger & Travel Profile", style="Card.TLabelframe")
        cat_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        for idx, (key, options) in enumerate(CATEGORICAL_OPTIONS.items()):
            ttk.Label(cat_card, text=key, style="Field.TLabel").grid(
                row=idx, column=0, sticky="w", pady=4, padx=(0, 10)
            )
            var = tk.StringVar(value=options[0])
            self.vars[key] = var
            combo = ttk.Combobox(cat_card, textvariable=var, values=options, state="readonly", width=22)
            combo.grid(row=idx, column=1, sticky="ew", pady=4)
        cat_card.columnconfigure(1, weight=1)

        # Middle row: 14 Service Ratings (0 - 5)
        ratings_card = ttk.LabelFrame(
            container,
            text="3. Service Quality Ratings (0 = Not Applicable / Poor, 5 = Excellent)",
            style="Card.TLabelframe",
        )
        ratings_card.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        for idx, col in enumerate(RATING_COLUMNS):
            row_idx = idx // 2
            col_offset = (idx % 2) * 2
            ttk.Label(ratings_card, text=col, style="Field.TLabel").grid(
                row=row_idx, column=col_offset, sticky="w", pady=4, padx=(8 if col_offset else 0, 10)
            )
            var = tk.StringVar(value="3")
            self.vars[col] = var
            spin = ttk.Spinbox(ratings_card, from_=0, to=5, textvariable=var, width=8)
            spin.grid(row=row_idx, column=col_offset + 1, sticky="w", pady=4, padx=(0, 16))
        ratings_card.columnconfigure(1, weight=1)
        ratings_card.columnconfigure(3, weight=1)

        # Action bar
        action_frame = ttk.Frame(container)
        action_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(
            action_frame,
            text="Predict Satisfaction",
            style="Primary.TButton",
            command=self.on_predict,
        ).pack(side=tk.LEFT)

        ttk.Button(
            action_frame,
            text="Sample: Satisfied Business",
            style="Secondary.TButton",
            command=lambda: self.load_preset("satisfied_business"),
        ).pack(side=tk.LEFT, padx=(10, 6))

        ttk.Button(
            action_frame,
            text="Sample: Dissatisfied Eco",
            style="Secondary.TButton",
            command=lambda: self.load_preset("dissatisfied_eco"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            action_frame,
            text="Clear All",
            style="Secondary.TButton",
            command=self.clear_fields,
        ).pack(side=tk.LEFT)

        # Result Card
        result_card = ttk.LabelFrame(container, text="Prediction Result", style="Card.TLabelframe")
        result_card.pack(fill=tk.X)

        self.result_label = tk.Label(
            result_card,
            text="Enter passenger details and click 'Predict Satisfaction'.",
            font=("Segoe UI", 12, "bold"),
            bg="#ffffff",
            fg="#334e68",
            anchor="w",
        )
        self.result_label.pack(fill=tk.X, pady=(0, 6))

        prob_row = ttk.Frame(result_card)
        prob_row.pack(fill=tk.X)
        self.prob_text = tk.StringVar(value="Satisfaction Probability: --")
        ttk.Label(prob_row, textvariable=self.prob_text, style="Field.TLabel").pack(side=tk.LEFT, padx=(0, 12))
        self.prob_bar = ttk.Progressbar(prob_row, orient=tk.HORIZONTAL, length=320, mode="determinate", maximum=100)
        self.prob_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def load_preset(self, preset_name: str) -> None:
        """Populate form fields with a representative passenger profile."""
        preset = SAMPLE_PRESETS[preset_name]
        for key, value in preset.items():
            if key in self.vars:
                self.vars[key].set(str(value))
        self.on_predict()

    def clear_fields(self) -> None:
        """Reset all input fields to blank/default state."""
        for key, var in self.vars.items():
            if key in CATEGORICAL_OPTIONS:
                var.set(CATEGORICAL_OPTIONS[key][0])
            else:
                var.set("")
        self.result_label.config(text="Fields cleared. Enter passenger details to predict.", fg="#334e68")
        self.prob_text.set("Satisfaction Probability: --")
        self.prob_bar["value"] = 0

    def on_predict(self) -> None:
        """Validate all inputs and run real-time prediction with XGBoost."""
        raw_values = {key: var.get() for key, var in self.vars.items()}
        payload = build_payload_from_vars(raw_values)
        try:
            result: PredictionResult = self.predictor.predict_passenger(payload)
        except ValueError as err:
            self.result_label.config(text=f"Validation Error: {err}", fg="#b00020")
            self.prob_text.set("Satisfaction Probability: --")
            self.prob_bar["value"] = 0
            messagebox.showerror("Invalid Input", str(err))
            return
        except Exception as err:  # pragma: no cover - defensive GUI fallback
            messagebox.showerror("Prediction Error", f"Unexpected error: {err}")
            return

        pct = result.satisfied_probability * 100
        self.prob_bar["value"] = pct
        self.prob_text.set(
            f"Satisfied Probability: {pct:.1f}% | Confidence: {result.confidence * 100:.1f}%"
        )
        if result.predicted_class == 1:
            self.result_label.config(text=f"Prediction: {result.label}", fg="#1b7f3a")
        else:
            self.result_label.config(text=f"Prediction: {result.label}", fg="#c0392b")


def main() -> None:
    root = tk.Tk()
    PassengerSatisfactionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
