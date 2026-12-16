"""Light/Dark card-based ttk theme and Win32 DWM title bar helper for Audio Upsampler."""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk

LIGHT_PALETTE: dict[str, str] = {
    "bg": "#eef2f7",
    "panel": "#ffffff",
    "surface": "#f8fafc",
    "surface_alt": "#e2e8f0",
    "border": "#cbd5e1",
    "fg": "#0f172a",
    "muted": "#475569",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "accent_soft": "#dbeafe",
    "accent_fg": "#1e40af",
    "success": "#15803d",
    "warn": "#b45309",
    "error": "#dc2626",
}

DARK_PALETTE: dict[str, str] = {
    "bg": "#181e29",
    "panel": "#222938",
    "surface": "#2b3346",
    "surface_alt": "#364159",
    "border": "#465470",
    "fg": "#f8fafc",
    "muted": "#cbd5e1",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "accent_soft": "#1e3a5f",
    "accent_fg": "#93c5fd",
    "success": "#4ade80",
    "warn": "#fbbf24",
    "error": "#f87171",
}

_ACTIVE_THEME = "light"


def get_active_theme() -> str:
    """Return currently active theme mode ('light' or 'dark')."""
    return _ACTIVE_THEME


def get_palette(mode: str | None = None) -> dict[str, str]:
    """Return color palette dictionary for the requested or active theme."""
    key = (mode or _ACTIVE_THEME).lower()
    return DARK_PALETTE if key == "dark" else LIGHT_PALETTE


def set_win32_titlebar_dark(win: tk.Misc, dark: bool) -> None:
    """Set Windows 10/11 title bar dark/light mode via dwmapi DwmSetWindowAttribute."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
        if not hwnd:
            return
        val = ctypes.c_int(1 if dark else 0)
        dwmapi = ctypes.windll.dwmapi
        for attr in (20, 19):
            dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(val),
                ctypes.sizeof(val),
            )
    except Exception:
        pass


def enable_win32_dark_titlebar(win: tk.Misc) -> None:
    """Backward-compatible wrapper enabling dark title bar."""
    set_win32_titlebar_dark(win, True)


def apply_theme(win: tk.Tk | tk.Toplevel, mode: str = "light") -> dict[str, str]:
    """Apply high-contrast Light (default) or Soft-Slate Dark card theme to a Tk window."""
    global _ACTIVE_THEME
    norm = "dark" if (mode or "").lower() == "dark" else "light"
    _ACTIVE_THEME = norm
    p = get_palette(norm)

    win.configure(bg=p["bg"])
    style = ttk.Style(win)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(
        ".",
        background=p["bg"],
        foreground=p["fg"],
        fieldbackground=p["surface"],
        bordercolor=p["border"],
        font=("Segoe UI", 9),
    )
    style.configure("TFrame", background=p["bg"])
    style.configure("TLabel", background=p["bg"], foreground=p["fg"])
    style.configure("Muted.TLabel", background=p["bg"], foreground=p["muted"])
    style.configure("Accent.TLabel", background=p["bg"], foreground=p["success"])

    # Card containers & child widgets
    style.configure(
        "Card.TLabelframe",
        background=p["panel"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        borderwidth=1,
        relief="solid",
        padding=(10, 5),
    )
    style.configure(
        "Card.TLabelframe.Label",
        background=p["panel"],
        foreground=p["accent_fg"],
        font=("Segoe UI", 9, "bold"),
    )
    style.configure("Card.TFrame", background=p["panel"])
    style.configure("Card.TLabel", background=p["panel"], foreground=p["fg"])
    style.configure("Card.Muted.TLabel", background=p["panel"], foreground=p["muted"])
    style.configure("Card.Sub.TLabel", background=p["panel"], foreground=p["accent_fg"], font=("Segoe UI", 8, "bold"))
    style.configure("Card.Accent.TLabel", background=p["panel"], foreground=p["success"])
    style.configure(
        "Card.TCheckbutton",
        background=p["panel"],
        foreground=p["fg"],
        indicatorbackground=p["surface"],
        indicatorforeground="#ffffff",
        upperbordercolor=p["border"],
        lowerbordercolor=p["border"],
        padding=(2, 2),
    )
    style.map(
        "Card.TCheckbutton",
        background=[("active", p["panel"])],
        indicatorbackground=[("selected", p["accent"]), ("active", p["surface_alt"])],
        indicatorforeground=[("selected", "#ffffff")],
    )

    # Buttons
    style.configure(
        "TButton",
        background=p["surface"],
        foreground=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        borderwidth=1,
        padding=(9, 4),
        relief="solid",
    )
    style.map(
        "TButton",
        background=[("active", p["surface_alt"]), ("disabled", p["panel"])],
        foreground=[("disabled", p["muted"])],
    )
    style.configure(
        "Secondary.TButton",
        background=p["surface"],
        foreground=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        borderwidth=1,
        padding=(8, 4),
        relief="solid",
    )
    style.map(
        "Secondary.TButton",
        background=[("active", p["surface_alt"]), ("disabled", p["panel"])],
        foreground=[("disabled", p["muted"])],
    )
    style.configure(
        "Secondary.TMenubutton",
        background=p["surface"],
        foreground=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        borderwidth=1,
        padding=(8, 4),
        relief="solid",
    )
    style.map(
        "Secondary.TMenubutton",
        background=[("active", p["surface_alt"]), ("disabled", p["panel"])],
        foreground=[("disabled", p["muted"])],
    )
    style.configure(
        "Card.TNotebook",
        background=p["panel"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        tabmargins=(0, 0, 0, 0),
    )
    style.configure(
        "Card.TNotebook.Tab",
        background=p["surface"],
        foreground=p["muted"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        padding=(10, 3),
        font=("Segoe UI", 9),
    )
    style.map(
        "Card.TNotebook.Tab",
        background=[("selected", p["panel"]), ("active", p["surface_alt"])],
        foreground=[("selected", p["accent_fg"]), ("active", p["fg"])],
        lightcolor=[("selected", p["panel"])],
    )
    style.configure(
        "Accent.TButton",
        background=p["accent"],
        foreground="#ffffff",
        bordercolor=p["accent"],
        lightcolor=p["accent"],
        darkcolor=p["accent_hover"],
        borderwidth=1,
        padding=(14, 5),
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "Accent.TButton",
        background=[("active", p["accent_hover"]), ("disabled", p["surface_alt"])],
        foreground=[("disabled", p["muted"])],
    )
    style.configure(
        "Preset.TButton",
        background=p["surface"],
        foreground=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        borderwidth=1,
        padding=(6, 2),
        relief="solid",
    )
    style.map(
        "Preset.TButton",
        background=[("active", p["surface_alt"])],
    )
    style.configure(
        "ActivePreset.TButton",
        background=p["accent_soft"],
        foreground=p["accent_fg"],
        bordercolor=p["accent"],
        lightcolor=p["accent"],
        darkcolor=p["accent"],
        borderwidth=1,
        padding=(6, 2),
        font=("Segoe UI", 9, "bold"),
        relief="solid",
    )
    style.map(
        "ActivePreset.TButton",
        background=[("active", p["accent_soft"])],
    )
    style.configure(
        "Danger.TButton",
        background=p["surface"],
        foreground=p["error"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        borderwidth=1,
        padding=(10, 5),
        relief="solid",
    )
    style.map(
        "Danger.TButton",
        background=[("active", p["surface_alt"]), ("disabled", p["panel"])],
        foreground=[("disabled", p["muted"])],
    )

    style.configure(
        "TCheckbutton",
        background=p["bg"],
        foreground=p["fg"],
        indicatorbackground=p["surface"],
        indicatorforeground="#ffffff",
        upperbordercolor=p["border"],
        lowerbordercolor=p["border"],
    )
    style.map(
        "TCheckbutton",
        background=[("active", p["bg"])],
        indicatorbackground=[("selected", p["accent"]), ("active", p["surface_alt"])],
        indicatorforeground=[("selected", "#ffffff")],
    )
    style.configure(
        "TEntry",
        fieldbackground=p["surface"],
        foreground=p["fg"],
        insertcolor=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        padding=3,
    )
    style.configure(
        "TCombobox",
        fieldbackground=p["surface"],
        background=p["surface"],
        foreground=p["fg"],
        arrowcolor=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        padding=3,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", p["surface"])],
        foreground=[("readonly", p["fg"])],
        selectbackground=[("readonly", p["surface"])],
        selectforeground=[("readonly", p["fg"])],
    )
    style.configure(
        "Treeview",
        background=p["panel"],
        fieldbackground=p["panel"],
        foreground=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        rowheight=23,
    )
    style.map(
        "Treeview",
        background=[("selected", p["accent"])],
        foreground=[("selected", "#ffffff")],
    )
    style.configure(
        "Treeview.Heading",
        background=p["surface_alt"],
        foreground=p["fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        relief="flat",
        font=("Segoe UI", 9, "bold"),
        padding=(6, 4),
    )
    style.map("Treeview.Heading", background=[("active", p["border"])])
    style.configure(
        "Horizontal.TProgressbar",
        background=p["accent"],
        troughcolor=p["surface_alt"],
        bordercolor=p["border"],
        lightcolor=p["accent"],
        darkcolor=p["accent"],
        thickness=13,
    )
    style.configure(
        "Horizontal.TScale",
        background=p["bg"],
        troughcolor=p["surface_alt"],
        bordercolor=p["border"],
    )
    style.configure(
        "Vertical.TScrollbar",
        background=p["surface_alt"],
        troughcolor=p["panel"],
        bordercolor=p["border"],
        lightcolor=p["surface_alt"],
        darkcolor=p["border"],
        arrowcolor=p["fg"],
        gripcount=0,
    )
    style.configure(
        "Horizontal.TScrollbar",
        background=p["surface_alt"],
        troughcolor=p["panel"],
        bordercolor=p["border"],
        lightcolor=p["surface_alt"],
        darkcolor=p["border"],
        arrowcolor=p["fg"],
        gripcount=0,
    )

    win.option_add("*TCombobox*Listbox.background", p["surface"])
    win.option_add("*TCombobox*Listbox.foreground", p["fg"])
    win.option_add("*TCombobox*Listbox.selectBackground", p["accent"])
    win.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    set_win32_titlebar_dark(win, norm == "dark")
    return p


def apply_dark_theme(win: tk.Tk | tk.Toplevel) -> dict[str, str]:
    """Apply the high-contrast Soft-Slate Dark theme."""
    return apply_theme(win, "dark")
