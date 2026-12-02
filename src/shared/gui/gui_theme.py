# -*- coding: utf-8 -*-
"""
Corporate-blue light/dark theme for the QuadML GUI and matplotlib plots.

apply_app_theme(app, dark=False) sets Fusion, QPalette, the stylesheet and
matplotlib rcParams. The app always starts light (DEFAULT_DARK_MODE); the
session toggle is not saved (save_dark_mode_pref is a no-op). Also provides
themed widgets, stylesheets, on-screen combo popups (install_combo_popup_theme)
and figure styling.
"""
from typing import Optional

from PyQt5.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSettings,
    QSize,
    QTimer,
    Qt,
    pyqtProperty,
)
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

THEME_SETTINGS_ORG = 'MLPipelineGUI'
THEME_SETTINGS_APP = 'MLPipeline'
THEME_SETTINGS_KEY = 'dark_mode'

# The app always starts in light mode (the user may switch to dark during the session).
DEFAULT_DARK_MODE = False

_dark_mode_active = False

LIGHT_TOKENS = {
    'main_bg': '#E2ECEF',
    'sidebar_bg': '#1591DC',
    'sidebar_title': '#FFFFFF',
    'main_title': '#1A303A',
    'group_bg': '#FFFFFF',
    'group_border': '#C4D1D6',
    'group_text': '#1A303A',
    'card_bg': '#F0F4F8',
    'card_border': '#D6E1E6',
    'method_name': '#2F3E46',
    'method_name_disabled': '#95A5A6',
    'label_text': '#2F3E46',
    'field_label': '#2F3E46',
    'muted_text': '#6C757D',
    'success_text': '#28A745',
    'accent': '#2A6F97',
    'accent_dark': '#014F86',
    'accent_pressed': '#013A63',
    'input_border': '#BACAD6',
    'input_bg': '#FFFFFF',
    'input_text': '#2F3E46',
    'input_focus': '#2A6F97',
    'btn_primary_text': '#FFFFFF',
    'btn_disabled_bg': '#BACAD6',
    'btn_disabled_text': '#E8EEF2',
    'secondary_btn_bg': '#FFFFFF',
    'secondary_btn_hover': '#D8E8F0',
    'scroll_area_bg': '#FFFFFF',
    'scroll_track': '#E8EEF2',
    'scroll_handle': '#8AA4B4',
    'content_panel_bg': '#FFFFFF',
    'content_panel_border': '#DEE2E6',
    'nav_step_text': '#FFFFFF',
    'nav_step_hover': '#1280C4',
    'separator': '#C0C0C0',
    'guide_banner_bg': '#E8F4F8',
    'guide_banner_border': '#2A6F97',
    'guide_banner_text': '#1A303A',
    'info_banner_bg': '#F8F9FA',
    'info_banner_border': '#D6E1E6',
    'info_banner_text': '#6C757D',
    'warning_banner_bg': '#FFF3CD',
    'warning_banner_border': '#FFC107',
    'warning_banner_text': '#856404',
    'error_banner_bg': '#FDECEA',
    'error_banner_border': '#E74C3C',
    'error_banner_text': '#C0392B',
    'data_split_hint_text': '#003366',
    'advanced_panel_bg': '#F8F9FA',
    'advanced_panel_border': '#D0D0D0',
    'theme_toggle_bg': '#2F3E46',
    'theme_toggle_text': '#FFFFFF',
    'theme_toggle_hover_bg': '#014F86',
    'theme_toggle_hover_text': '#FFFFFF',
    'checkbox_bg': '#FFFFFF',
    'combo_popup_bg': '#FFFFFF',
    'combo_item_hover_bg': '#D8E8F0',
    'combo_item_hover_text': '#1A303A',
    'combo_selection_text': '#FFFFFF',
    'toggle_on': '#2A6F97',
    'toggle_off': '#BACAD6',
    'toggle_disabled_on': '#D8E0E6',
    'toggle_disabled_off': '#E2E8EC',
    'toggle_thumb': '#FFFFFF',
    'toggle_thumb_disabled': '#F0F4F8',
    'welcome_gradient_start': '#2A6F97',
    'welcome_gradient_end': '#014F86',
}

DARK_TOKENS = {
    'main_bg': '#0B0F12',
    'sidebar_bg': '#161E22',
    'sidebar_title': '#ECEFF1',
    'main_title': '#E2ECEF',
    'group_bg': '#172026',
    'group_border': '#2C3B42',
    'group_text': '#E2ECEF',
    'card_bg': '#223038',
    'card_border': '#2C3B42',
    'method_name': '#CFD8DC',
    'method_name_disabled': '#78909C',
    'label_text': '#CFD8DC',
    'field_label': '#CFD8DC',
    'muted_text': '#90A4AE',
    'success_text': '#66BB6A',
    'accent': '#4AA3DF',
    'accent_dark': '#69B3E7',
    'accent_pressed': '#358CC9',
    'input_border': '#3A4D56',
    'input_bg': '#1C2830',
    'input_text': '#ECEFF1',
    'input_focus': '#4AA3DF',
    'btn_primary_text': '#0B0F12',
    'btn_disabled_bg': '#2C3B42',
    'btn_disabled_text': '#78909C',
    'secondary_btn_bg': '#1C2830',
    'secondary_btn_hover': '#223038',
    'scroll_area_bg': '#172026',
    'scroll_track': '#1C2830',
    'scroll_handle': '#3A4D56',
    'content_panel_bg': '#172026',
    'content_panel_border': '#2C3B42',
    'nav_step_text': '#B0BEC5',
    'nav_step_hover': '#2C3B42',
    'separator': '#3A4D56',
    'guide_banner_bg': '#1C2830',
    'guide_banner_border': '#4AA3DF',
    'guide_banner_text': '#E2ECEF',
    'info_banner_bg': '#1C2830',
    'info_banner_border': '#2C3B42',
    'info_banner_text': '#90A4AE',
    'warning_banner_bg': '#3D3520',
    'warning_banner_border': '#B8860B',
    'warning_banner_text': '#FFD54F',
    'error_banner_bg': '#3D2020',
    'error_banner_border': '#E74C3C',
    'error_banner_text': '#FFAB91',
    'data_split_hint_text': '#FFFFFF',
    'advanced_panel_bg': '#1C2830',
    'advanced_panel_border': '#2C3B42',
    'theme_toggle_bg': '#E2ECEF',
    'theme_toggle_text': '#161E22',
    'theme_toggle_hover_bg': '#CFD8DC',
    'theme_toggle_hover_text': '#0B0F12',
    'checkbox_bg': '#1C2830',
    'combo_popup_bg': '#1C2830',
    'combo_item_hover_bg': '#FFFFFF',
    'combo_item_hover_text': '#1A303A',
    'combo_selection_text': '#ECEFF1',
    'toggle_on': '#4AA3DF',
    'toggle_off': '#3A4D56',
    'toggle_disabled_on': '#2C3B42',
    'toggle_disabled_off': '#223038',
    'toggle_thumb': '#FFFFFF',
    'toggle_thumb_disabled': '#90A4AE',
    'welcome_gradient_start': '#1C3D52',
    'welcome_gradient_end': '#0B0F12',
}

# Light palette constants, kept for backward compatibility
ACCENT = LIGHT_TOKENS['accent']
ACCENT_DARK = LIGHT_TOKENS['accent_dark']
ACCENT_LIGHT = LIGHT_TOKENS['main_bg']
SIDEBAR_BG = LIGHT_TOKENS['sidebar_bg']
TEXT_PRIMARY = LIGHT_TOKENS['main_title']
TEXT_SECONDARY = LIGHT_TOKENS['label_text']
BORDER = LIGHT_TOKENS['group_border']
CARD_BG = LIGHT_TOKENS['card_bg']


def is_dark_mode() -> bool:
    return _dark_mode_active


def set_dark_mode(dark: bool) -> None:
    global _dark_mode_active
    _dark_mode_active = bool(dark)


def get_startup_dark_mode() -> bool:
    """Return theme flag for application launch (always light by default)."""
    return DEFAULT_DARK_MODE


def load_dark_mode_pref() -> bool:
    """Deprecated: startup always uses light mode."""
    return DEFAULT_DARK_MODE


def save_dark_mode_pref(dark: bool) -> None:
    """No-op: theme preference is not persisted; each launch starts in light mode."""
    del dark


def theme_tokens(dark: Optional[bool] = None) -> dict:
    if dark is None:
        dark = is_dark_mode()
    return DARK_TOKENS if dark else LIGHT_TOKENS


def _hex_to_rgb(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f'#{r:02x}{g:02x}{b:02x}'


def darken_hex(hex_color: str, factor: float = 0.15) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    return _rgb_to_hex(
        max(0, int(r * (1 - factor))),
        max(0, int(g * (1 - factor))),
        max(0, int(b * (1 - factor))),
    )


BRAND_BUTTON_SHADES_LIGHT = [
    '#2A6F97',
    '#014F86',
    '#2F3E46',
    '#356B85',
    '#4682A9',
    '#52796F',
    '#1A303A',
    '#3D8AB5',
]

BRAND_BUTTON_SHADES_DARK = [
    '#4AA3DF',
    '#358CC9',
    '#5A7A8A',
    '#3A5A6A',
    '#69B3E7',
    '#52796F',
    '#2C3B42',
    '#4AA3DF',
]


def brand_button_shades(dark: Optional[bool] = None) -> list:
    if dark is None:
        dark = is_dark_mode()
    return list(BRAND_BUTTON_SHADES_DARK if dark else BRAND_BUTTON_SHADES_LIGHT)


def brand_shade_for_index(index: int, dark: Optional[bool] = None) -> str:
    shades = brand_button_shades(dark)
    return shades[index % len(shades)]


def _button_qss(
    bg: str,
    hover: str,
    pressed: str,
    *,
    text: str = '#FFFFFF',
    border: str = 'none',
    radius: str = '8px',
    font_size: str = '13px',
    font_weight: str = 'bold',
    padding: str = '10px',
    checked_bg: Optional[str] = None,
    checked_border: Optional[str] = None,
) -> str:
    checked_block = ''
    if checked_bg is not None:
        cb_border = checked_border if checked_border is not None else border
        checked_block = f"""
    QPushButton:checked {{
        background-color: {checked_bg};
        border: {cb_border};
    }}"""
    return f"""
    QPushButton {{
        background-color: {bg};
        color: {text};
        border: {border};
        border-radius: {radius};
        font-size: {font_size};
        font-weight: {font_weight};
        padding: {padding};
    }}
    QPushButton:hover {{
        background-color: {hover};
    }}
    QPushButton:pressed {{
        background-color: {pressed};
    }}{checked_block}
    """


def brand_primary_button_qss(
    *,
    dark: Optional[bool] = None,
    radius: str = '8px',
    font_size: str = '14px',
    padding: str = '12px',
    border: str = 'none',
) -> str:
    t = theme_tokens(dark)
    return _button_qss(
        t['accent'],
        t['accent_dark'],
        t['accent_pressed'],
        text=t['btn_primary_text'],
        border=border,
        radius=radius,
        font_size=font_size,
        padding=padding,
    )


def brand_secondary_button_qss(
    *,
    dark: Optional[bool] = None,
    radius: str = '8px',
    font_size: str = '14px',
    padding: str = '12px',
) -> str:
    t = theme_tokens(dark)
    return f"""
    QPushButton {{
        background-color: {t['secondary_btn_bg']};
        color: {t['accent']};
        border: 2px solid {t['accent']};
        border-radius: {radius};
        font-size: {font_size};
        font-weight: bold;
        padding: {padding};
    }}
    QPushButton:hover {{
        background-color: {t['accent']};
        color: {t['btn_primary_text']};
    }}
    QPushButton:pressed {{
        background-color: {t['accent_pressed']};
        color: {t['btn_primary_text']};
    }}
    """


def brand_muted_button_qss(
    *,
    dark: Optional[bool] = None,
    radius: str = '8px',
    font_size: str = '10px',
    padding: str = '8px',
) -> str:
    """Neutral secondary action (clear, remove) using sidebar slate tones."""
    t = theme_tokens(dark)
    bg = t['sidebar_bg']
    hover = darken_hex(bg, 0.08)
    pressed = darken_hex(bg, 0.18)
    return _button_qss(
        bg,
        hover,
        pressed,
        text='#FFFFFF',
        border='none',
        radius=radius,
        font_size=font_size,
        padding=padding,
    )


def brand_compact_button_qss(
    variant: str = 'primary',
    *,
    dark: Optional[bool] = None,
    radius: str = '5px',
    font_size: str = '11px',
    padding: str = '8px',
) -> str:
    if variant == 'secondary':
        return brand_secondary_button_qss(
            dark=dark,
            radius=radius,
            font_size=font_size,
            padding=padding,
        )
    if variant == 'muted':
        return brand_muted_button_qss(
            dark=dark,
            radius=radius,
            font_size=font_size,
            padding=padding,
        )
    return brand_primary_button_qss(
        dark=dark,
        radius=radius,
        font_size=font_size,
        padding=padding,
    )


def brand_section_toggle_button_qss(
    *,
    dark: Optional[bool] = None,
    font_size: str = '14px',
    padding: str = '10px',
) -> str:
    t = theme_tokens(dark)
    return _button_qss(
        t['accent'],
        t['accent_dark'],
        t['accent_pressed'],
        text=t['btn_primary_text'],
        border='none',
        radius='8px',
        font_size=font_size,
        padding=padding,
        checked_bg=t['accent_dark'],
        checked_border=f"3px solid {t['accent_pressed']}",
    )


def brand_color_button_qss(
    color: str,
    *,
    dark: Optional[bool] = None,
    radius: str = '10px',
    font_size: str = '11px',
    padding: str = '10px',
    include_disabled: bool = False,
) -> str:
    """Same look as brand_chart_button_qss, but takes an explicit hex color
    instead of a palette index, for buttons whose color must match across
    panels (e.g. the same chart type on different pages)."""
    t = theme_tokens(dark)
    hover = darken_hex(color, 0.12)
    pressed = darken_hex(color, 0.22)
    text = t['btn_primary_text']
    disabled_block = ''
    if include_disabled:
        disabled_block = f"""
    QPushButton:disabled {{
        background-color: {t['btn_disabled_bg']};
        color: {t['btn_disabled_text']};
    }}"""
    return _button_qss(
        color,
        hover,
        pressed,
        text=text,
        border='none',
        radius=radius,
        font_size=font_size,
        padding=padding,
    ) + disabled_block


def brand_chart_button_qss(
    index: int,
    *,
    dark: Optional[bool] = None,
    radius: str = '10px',
    font_size: str = '11px',
    padding: str = '10px',
    include_disabled: bool = False,
) -> str:
    return brand_color_button_qss(
        brand_shade_for_index(index, dark),
        dark=dark, radius=radius, font_size=font_size,
        padding=padding, include_disabled=include_disabled,
    )


def brand_action_button_qss(
    *,
    dark: Optional[bool] = None,
    radius: str = '5px',
    font_size: str = '12px',
    padding: str = '8px',
    include_disabled: bool = False,
) -> str:
    t = theme_tokens(dark)
    disabled_block = ''
    if include_disabled:
        disabled_block = f"""
    QPushButton:disabled {{
        background-color: {t['btn_disabled_bg']};
        color: {t['btn_disabled_text']};
    }}"""
    return _button_qss(
        t['accent'],
        t['accent_dark'],
        t['accent_pressed'],
        text=t['btn_primary_text'],
        border='none',
        radius=radius,
        font_size=font_size,
        padding=padding,
    ) + disabled_block


def brand_export_plot_button_qss(*, dark: Optional[bool] = None) -> str:
    t = theme_tokens(dark)
    return f"""
    QPushButton {{
        background-color: {t['btn_disabled_bg']};
        color: {t['btn_disabled_text']};
        border: none;
        border-radius: 6px;
        font-size: 11px;
        font-weight: bold;
    }}
    QPushButton:enabled {{
        background-color: {t['accent']};
        color: {t['btn_primary_text']};
    }}
    QPushButton:enabled:hover {{
        background-color: {t['accent_dark']};
    }}
    """


def performance_metrics_table_qss(*, dark: Optional[bool] = None) -> str:
    """QSS for Performance Comparison summary / ranking tables."""
    t = theme_tokens(dark)
    header_hover = darken_hex('#6c5ce7', 0.08) if not dark else '#5f3dc4'
    header_pressed = darken_hex('#6c5ce7', 0.18) if not dark else '#4c2f9a'
    return f"""
    QTableWidget {{
        gridline-color: {t['content_panel_border']};
        background-color: {t['content_panel_bg']};
        alternate-background-color: {t['card_bg']};
        color: {t['label_text']};
    }}
    QTableWidget::item {{
        padding: 8px;
        border-bottom: 1px solid {t['content_panel_border']};
        color: {t['label_text']};
    }}
    QHeaderView::section {{
        background-color: #6c5ce7;
        color: white;
        padding: 10px;
        border: none;
        font-weight: bold;
    }}
    QHeaderView::section:hover {{
        background-color: {header_hover};
        cursor: pointer;
    }}
    QHeaderView::section:pressed {{
        background-color: {header_pressed};
    }}
    """


def performance_comparison_tabs_qss(*, dark: Optional[bool] = None) -> str:
    """QSS for Performance Comparison dialog tab widget."""
    t = theme_tokens(dark)
    return f"""
    QTabWidget::pane {{
        border: 1px solid {t['content_panel_border']};
        border-radius: 6px;
        background: {t['content_panel_bg']};
    }}
    QTabBar::tab {{
        background: {t['card_bg']};
        color: {t['label_text']};
        border: 1px solid {t['content_panel_border']};
        padding: 10px 20px;
        margin-right: 2px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
    }}
    QTabBar::tab:selected {{
        background: {t['content_panel_bg']};
        color: {t['main_title']};
        border-bottom-color: {t['content_panel_bg']};
    }}
    """


def brand_small_button_qss(
    variant: str = 'primary',
    *,
    dark: Optional[bool] = None,
) -> str:
    if variant == 'secondary':
        return brand_secondary_button_qss(
            dark=dark,
            radius='4px',
            font_size='11px',
            padding='6px',
        )
    return brand_primary_button_qss(
        dark=dark,
        radius='4px',
        font_size='11px',
        padding='6px',
    )


def _build_palette(tokens: dict) -> QPalette:
    """Application palette so unstylized widgets follow light/dark tokens."""
    palette = QPalette()
    window = QColor(tokens['content_panel_bg'])
    text = QColor(tokens['label_text'])
    base = QColor(tokens['input_bg'])
    button = QColor(tokens['secondary_btn_bg'])
    border = QColor(tokens['group_border'])
    accent = QColor(tokens['accent'])
    accent_text = QColor(tokens['btn_primary_text'])

    palette.setColor(QPalette.Window, window)
    palette.setColor(QPalette.WindowText, text)
    palette.setColor(QPalette.Base, base)
    palette.setColor(QPalette.AlternateBase, QColor(tokens['card_bg']))
    palette.setColor(QPalette.Text, QColor(tokens['input_text']))
    palette.setColor(QPalette.Button, button)
    palette.setColor(QPalette.ButtonText, QColor(tokens['input_text']))
    palette.setColor(QPalette.BrightText, accent)
    palette.setColor(QPalette.Link, accent)
    palette.setColor(QPalette.Highlight, accent)
    palette.setColor(QPalette.HighlightedText, accent_text)
    palette.setColor(QPalette.ToolTipBase, base)
    palette.setColor(QPalette.ToolTipText, QColor(tokens['input_text']))
    palette.setColor(QPalette.Light, border)
    palette.setColor(QPalette.Midlight, border)
    palette.setColor(QPalette.Mid, border)
    palette.setColor(QPalette.Dark, border)
    palette.setColor(QPalette.Shadow, border)
    return palette


def get_app_stylesheet(dark: bool = False) -> str:
    """Global QSS for the ML platform."""
    t = DARK_TOKENS if dark else LIGHT_TOKENS
    return f"""
QMainWindow {{
    background-color: {t['main_bg']};
}}

QWidget#Sidebar {{
    background-color: {t['sidebar_bg']};
    border: none;
    min-width: 200px;
    max-width: 200px;
}}

QScrollArea#SidebarScroll {{
    background-color: {t['sidebar_bg']};
    border: none;
    border-top-right-radius: 12px;
}}

QScrollArea#SidebarScroll > QWidget {{
    background-color: {t['sidebar_bg']};
}}

QScrollArea#SidebarScroll QScrollBar:vertical {{
    background: {t['sidebar_bg']};
    width: 8px;
    margin: 2px;
}}

QScrollArea#SidebarScroll QScrollBar::handle:vertical {{
    background: {t['accent_dark']};
    border-radius: 4px;
    min-height: 24px;
}}

QScrollArea#SidebarScroll QScrollBar::add-line:vertical,
QScrollArea#SidebarScroll QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QWidget#LeftNavColumn {{
    background-color: {t['sidebar_bg']};
    border-top-right-radius: 12px;
    min-width: 200px;
    max-width: 200px;
}}

QWidget#SidebarTeamLogo {{
    background-color: #ffffff;
    border-bottom-right-radius: 12px;
    border: none;
    min-width: 200px;
    max-width: 200px;
}}

QLabel#SidebarTeamLogoImage {{
    background: transparent;
    border: none;
}}

QLabel#SidebarTitle {{
    color: {t['sidebar_title']};
    font-size: 16px;
    font-weight: bold;
    padding: 12px 8px;
}}

QLabel#MainTitle {{
    color: {t['main_title']};
    font-size: 22px;
    font-weight: bold;
}}

QFrame#AppHeaderDivider {{
    background-color: {t['accent']};
    border: none;
    max-height: 2px;
}}

QWidget#ContentPanel {{
    background-color: {t['content_panel_bg']};
    border-radius: 10px;
    border: 2px solid {t['content_panel_border']};
}}

QWidget#WelcomePage {{
    background-color: {t['content_panel_bg']};
}}

QLabel#WelcomeLogoFull {{
    background: transparent;
    border: none;
}}

QWidget#WelcomeCard {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 {t['welcome_gradient_start']}, stop:1 {t['welcome_gradient_end']});
    border-radius: 15px;
    padding: 20px;
    margin: 15px;
    border: 2px solid {t['group_border']};
}}

QWidget#MethodCard {{
    background-color: {t['card_bg']};
    border: 1px solid {t['card_border']};
    border-radius: 8px;
}}

QWidget#MethodCardCompact {{
    background-color: {t['card_bg']};
    border: 1px solid {t['card_border']};
    border-radius: 6px;
}}

QWidget#ClusteringMethodCard {{
    background-color: {t['card_bg']};
    border: 1px solid {t['card_border']};
    border-radius: 6px;
}}

QLabel#ClusteringMethodName {{
    color: {t['method_name']};
    font-size: 12px;
    font-weight: bold;
}}

QWidget#SurvivalMethodCard {{
    background-color: {t['card_bg']};
    border: 1px solid {t['card_border']};
    border-radius: 6px;
}}

QLabel#SurvivalMethodName {{
    color: {t['method_name']};
    font-size: 12px;
    font-weight: bold;
}}

QLabel#SurvivalMethodNameDisabled {{
    color: {t['method_name_disabled']};
    font-size: 12px;
    font-weight: bold;
    font-style: italic;
}}

QLabel#SurvivalMethodNameDescriptive {{
    color: {t['accent']};
    font-size: 12px;
    font-weight: bold;
}}

QLabel#MethodCardSummary {{
    color: {t['muted_text']};
    font-size: 11px;
    font-weight: normal;
    background: transparent;
    border: none;
    padding: 0;
}}

QLabel#MethodName {{
    color: {t['method_name']};
    font-size: 13px;
    font-weight: bold;
}}

QLabel#MethodNameCompact {{
    color: {t['method_name']};
    font-size: 10px;
    font-weight: bold;
}}

QLabel#MethodNameMedium {{
    color: {t['method_name']};
    font-size: 11px;
    font-weight: bold;
}}

QLabel#MethodNameFeatureCompact {{
    color: {t['method_name']};
    font-size: 13px;
    font-weight: bold;
}}

QLabel#MethodNameCompactDisabled {{
    color: {t['method_name_disabled']};
    font-size: 10px;
    font-weight: bold;
    font-style: italic;
}}

QLabel#MethodNameFeatureCompactDisabled {{
    color: {t['method_name_disabled']};
    font-size: 13px;
    font-weight: bold;
    font-style: italic;
}}

QLabel#MethodNameDescriptive {{
    color: {t['accent']};
    font-size: 13px;
    font-weight: bold;
}}

QLabel#MethodNameDescriptiveCompact {{
    color: {t['accent']};
    font-size: 11px;
    font-weight: bold;
}}

QLabel#MethodNameDisabled {{
    color: {t['method_name_disabled']};
    font-size: 13px;
    font-weight: bold;
    font-style: italic;
}}

QWidget#MethodRow, QWidget#MethodRowContainer {{
    background: transparent;
    border: none;
}}

QLabel#InlineParamLabel, QLabel#FieldLabel {{
    color: {t['field_label']};
    font-size: 11px;
    font-weight: bold;
    border: none;
    background: transparent;
    padding: 0 2px;
}}

QLabel#DataSplitLabel {{
    color: {t['field_label']};
    font-size: 13px;
    font-weight: bold;
    border: none;
    background: transparent;
    padding: 0 2px;
}}

QLabel#MutedLabel {{
    color: {t['muted_text']};
    font-size: 12px;
}}

QLabel#DataSplitHint {{
    color: {t['data_split_hint_text']};
    font-family: Arial;
    font-size: 10pt;
}}

QLabel#SuccessHint {{
    color: {t['success_text']};
    font-size: 13px;
    font-weight: bold;
}}

QLabel {{
    color: {t['label_text']};
    font-size: 13px;
}}

QWidget#GuideBanner {{
    background-color: {t['guide_banner_bg']};
    border: 1px solid {t['guide_banner_border']};
    border-radius: 6px;
}}

QLabel#GuideLabel {{
    color: {t['guide_banner_text']};
    font-size: 11px;
    font-weight: bold;
}}

QWidget#AdvancedConfigPanel {{
    border: 1px solid {t['advanced_panel_border']};
    border-radius: 4px;
    background-color: {t['advanced_panel_bg']};
    padding: 6px;
    margin-top: 3px;
}}

QFrame#ColumnSeparator {{
    color: {t['separator']};
    background: {t['separator']};
    max-width: 2px;
}}

QGroupBox {{
    background-color: {t['group_bg']};
    border: 1px solid {t['group_border']};
    border-radius: 10px;
    margin-top: 18px;
    font-size: 14px;
    font-weight: bold;
    color: {t['group_text']};
    padding: 22px 14px 14px 14px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: 2px;
    padding: 0 8px;
    color: {t['group_text']};
    background: {t['group_bg']};
}}

QGroupBox#CompactSectionGroup {{
    margin-top: 10px;
    padding: 10px 10px 12px 10px;
    font-size: 12px;
}}

QGroupBox#CompactSectionGroup::title {{
    left: 10px;
    top: 1px;
    padding: 0 6px;
}}

QGroupBox#correlation_analysis_group, QGroupBox#excessive_missing_drop_group {{
    margin-top: 10px;
    padding: 10px 10px 12px 10px;
    font-size: 13px;
}}

QGroupBox#correlation_analysis_group::title, QGroupBox#excessive_missing_drop_group::title {{
    left: 10px;
    top: 1px;
    padding: 0 6px;
}}

QPushButton {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    font-weight: bold;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 13px;
}}

QPushButton:hover {{
    background-color: {t['accent_dark']};
}}

QPushButton:pressed {{
    background-color: {t['accent_pressed']};
}}

QPushButton:disabled {{
    background-color: {t['btn_disabled_bg']};
    color: {t['btn_disabled_text']};
}}

QPushButton#ThemeToggle {{
    background-color: {t['theme_toggle_bg']};
    color: {t['theme_toggle_text']};
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
}}

QPushButton#ThemeToggle:hover {{
    background-color: {t['theme_toggle_hover_bg']};
    color: {t['theme_toggle_hover_text']};
}}

QPushButton#AboutButton {{
    background-color: {t['theme_toggle_bg']};
    color: {t['theme_toggle_text']};
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
}}

QPushButton#AboutButton:hover {{
    background-color: {t['theme_toggle_hover_bg']};
    color: {t['theme_toggle_hover_text']};
}}

QPushButton#ActionBtn, QPushButton#BottomNavPrimary {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    font-weight: bold;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 16px;
}}

QPushButton#ActionBtn:hover, QPushButton#BottomNavPrimary:hover {{
    background-color: {t['accent_dark']};
}}

QPushButton#BottomNavSecondary {{
    background-color: {t['secondary_btn_bg']};
    color: {t['accent']};
    border: 2px solid {t['accent']};
    font-weight: bold;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 16px;
}}

QPushButton#BottomNavSecondary:hover {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
}}

QPushButton#NavCategoryButton {{
    font-size: 14px;
    font-weight: bold;
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    border: none;
    border-radius: 7px;
    padding: 4px 0;
}}

QPushButton#NavCategoryButton:hover {{
    background-color: {t['accent_dark']};
}}

QPushButton#NavCategoryButton:checked {{
    background-color: {t['accent_dark']};
}}

QPushButton#NavStepButton {{
    font-size: 11px;
    font-weight: bold;
    background-color: transparent;
    color: {t['nav_step_text']};
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 6px 4px 10px;
    text-align: left;
}}

QPushButton#NavStepButton:hover {{
    background-color: {t['nav_step_hover']};
}}

QPushButton#NavStepButton:checked {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    border-color: {t['accent']};
}}

QPushButton#SecondaryButton, QPushButton#ConfigButton {{
    background-color: {t['secondary_btn_bg']};
    color: {t['accent']};
    border: 1.5px solid {t['accent']};
    font-weight: bold;
}}

QPushButton#ConfigButton {{
    font-size: 11px;
    padding: 6px 10px;
}}

QPushButton#SecondaryButton:hover, QPushButton#ConfigButton:hover {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
}}

QPushButton#AutoDetectButton {{
    background-color: {t['secondary_btn_bg']};
    color: {t['accent']};
    border: 1.5px solid {t['accent']};
    font-size: 10px;
    font-weight: bold;
    padding: 2px 6px;
}}

QPushButton#AutoDetectButton:hover {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
}}

QPushButton#GuideActionButton {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    border: none;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
    padding: 4px 10px;
}}

QPushButton#GuideActionButton:hover {{
    background-color: {t['accent_dark']};
}}

QPushButton#InfoButton {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    border: 2px solid {t['accent']};
    border-radius: 12px;
    font-weight: bold;
    font-size: 12px;
    padding: 0px;
    margin: 0px;
    min-width: 25px;
    max-width: 25px;
    min-height: 25px;
    max-height: 25px;
}}

QPushButton#InfoButton:hover {{
    background-color: {t['accent_dark']};
    border-color: {t['accent_dark']};
}}

QPushButton#InfoButton:disabled {{
    background-color: {t['btn_disabled_bg']};
    border-color: {t['btn_disabled_bg']};
    color: {t['btn_disabled_text']};
}}

QPushButton#InfoButtonSmall {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    border: 2px solid {t['accent']};
    border-radius: 12px;
    font-weight: bold;
    font-size: 12px;
    padding: 0;
    min-width: 25px;
    max-width: 25px;
    min-height: 25px;
    max-height: 25px;
}}

QPushButton#InfoButtonSmall:hover {{
    background-color: {t['accent_dark']};
    border-color: {t['accent_dark']};
}}

QPushButton#InfoButtonLarge {{
    background-color: {t['accent']};
    color: {t['btn_primary_text']};
    border: 2px solid {t['accent']};
    border-radius: 20px;
    font-weight: bold;
    font-size: 17px;
    padding: 0;
    min-width: 40px;
    max-width: 40px;
    min-height: 40px;
    max-height: 40px;
}}

QPushButton#InfoButtonLarge:hover {{
    background-color: {t['accent_dark']};
    border-color: {t['accent_dark']};
}}

QLabel#WelcomeTitle {{
    font-size: 36px;
    font-weight: bold;
    color: #FFFFFF;
    background: transparent;
    border: none;
    padding: 10px;
}}

QCheckBox {{
    font-size: 13px;
    color: {t['label_text']};
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border: 1.5px solid {t['accent']};
    border-radius: 4px;
    background: {t['checkbox_bg']};
}}

QCheckBox::indicator:checked {{
    background-color: {t['accent']};
}}

QLineEdit, QTextEdit, QTextEdit#InfoDialogText, QTextBrowser#InfoDialogText {{
    border: 1px solid {t['input_border']};
    border-radius: 6px;
    padding: 6px 10px;
    background-color: {t['input_bg']};
    color: {t['input_text']};
    font-size: 13px;
}}

QLineEdit:focus, QTextEdit:focus {{
    border: 1.5px solid {t['input_focus']};
}}

QSpinBox, QDoubleSpinBox, QComboBox {{
    border: 1px solid {t['input_border']};
    border-radius: 6px;
    padding: 4px 8px;
    background-color: {t['input_bg']};
    color: {t['input_text']};
    font-size: 13px;
    min-height: 20px;
}}

QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1.5px solid {t['input_focus']};
}}

QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: {t['btn_disabled_bg']};
    color: {t['btn_disabled_text']};
}}

QDoubleSpinBox#DataSplitSpin {{
    font-size: 14px;
    font-weight: bold;
    padding: 6px 10px;
    min-height: 28px;
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox::down-arrow {{
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 5px solid {t['accent']};
    margin-right: 6px;
}}

QComboBox QAbstractItemView {{
    border: 1px solid {t['accent']};
    border-radius: 6px;
    background-color: {t['combo_popup_bg']};
    color: {t['input_text']};
    selection-background-color: {t['accent']};
    selection-color: {t['combo_selection_text']};
    outline: none;
}}

QComboBox QAbstractItemView::item {{
    padding: 8px 12px;
    min-height: 28px;
    color: {t['input_text']};
}}

QComboBox QAbstractItemView::item:hover {{
    background-color: {t['combo_item_hover_bg']};
    color: {t['input_text']};
}}

QComboBox QAbstractItemView::item:selected {{
    background-color: {t['accent']};
    color: {t['combo_selection_text']};
}}

QComboBox QListView {{
    background-color: {t['combo_popup_bg']};
    color: {t['input_text']};
    border: 1px solid {t['accent']};
    outline: none;
}}

QComboBox QListView::item {{
    padding: 8px 12px;
    min-height: 28px;
    color: {t['input_text']};
}}

QComboBox QListView::item:hover {{
    background-color: {t['combo_item_hover_bg']};
    color: {t['input_text']};
}}

QComboBox QListView::item:selected {{
    background-color: {t['accent']};
    color: {t['combo_selection_text']};
}}

QScrollArea {{
    border: 1px solid {t['group_border']};
    border-radius: 8px;
    background-color: {t['scroll_area_bg']};
}}

QAbstractScrollArea::viewport {{
    background-color: {t['scroll_area_bg']};
}}

QScrollArea > QWidget > QWidget {{
    background-color: {t['scroll_area_bg']};
}}

QScrollBar:vertical {{
    background: {t['scroll_track']};
    width: 12px;
    border-radius: 6px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: {t['scroll_handle']};
    border-radius: 6px;
    min-height: 24px;
}}

QScrollBar::handle:vertical:hover {{
    background: {t['accent']};
}}

QSlider::groove:horizontal {{
    border: 1px solid {t['group_border']};
    height: 8px;
    background: {t['scroll_track']};
    border-radius: 4px;
}}

QSlider::handle:horizontal {{
    background: {t['accent']};
    border: 2px solid {t['accent']};
    width: 18px;
    height: 18px;
    border-radius: 9px;
    margin: -6px 0;
}}

QSlider::sub-page:horizontal {{
    background: {t['accent']};
    border-radius: 4px;
}}

QPushButton#ToggleSwitch {{
    background-color: transparent;
    border: none;
    padding: 0;
    min-width: 44px;
    max-width: 44px;
    min-height: 22px;
    max-height: 22px;
}}

QPushButton#ToggleSwitch:hover,
QPushButton#ToggleSwitch:pressed,
QPushButton#ToggleSwitch:disabled {{
    background-color: transparent;
}}

QStackedWidget {{
    background-color: {t['content_panel_bg']};
}}

QListWidget {{
    background-color: {t['input_bg']};
    color: {t['input_text']};
    border: 1px solid {t['input_border']};
    border-radius: 6px;
}}

QListWidget::item {{
    padding: 6px 10px;
}}

QListWidget::item:selected {{
    background-color: {t['accent']};
    color: {t['combo_selection_text']};
}}

QProgressBar {{
    border: 1px solid {t['input_border']};
    border-radius: 6px;
    background-color: {t['scroll_track']};
    color: {t['label_text']};
    text-align: center;
}}

QProgressBar::chunk {{
    background-color: {t['accent']};
    border-radius: 5px;
}}
"""


MATPLOTLIB_LIGHT = {
    'figure': '#FFFFFF',
    'axes': '#FFFFFF',
    'canvas': '#FFFFFF',
    'text': '#2D3436',
    'tick': '#2D3436',
    'label': '#2D3436',
    'title': '#2D3436',
    'grid': '#E0E0E0',
    'spine': '#CCCCCC',
    'legend_face': '#FFFFFF',
    'legend_edge': '#CCCCCC',
    'annotation': '#000000',
    'bar_edge': '#FFFFFF',
}

MATPLOTLIB_DARK = {
    'figure': '#172026',
    'axes': '#172026',
    'canvas': '#172026',
    'text': '#E2ECEF',
    'tick': '#CFD8DC',
    'label': '#CFD8DC',
    'title': '#E2ECEF',
    'grid': '#2C3B42',
    'spine': '#3A4D56',
    'legend_face': '#1C2830',
    'legend_edge': '#3A4D56',
    'annotation': '#ECEFF1',
    'bar_edge': '#3A4D56',
}


def matplotlib_theme_tokens(dark: Optional[bool] = None) -> dict:
    """Colors for on-screen matplotlib charts aligned with the Qt theme."""
    if dark is None:
        dark = is_dark_mode()
    return dict(MATPLOTLIB_DARK if dark else MATPLOTLIB_LIGHT)


def configure_matplotlib_theme(dark: Optional[bool] = None) -> None:
    """Apply light/dark matplotlib rcParams for GUI chart rendering."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = matplotlib_theme_tokens(dark)
    plt.rcParams.update({
        'figure.facecolor': t['figure'],
        'axes.facecolor': t['axes'],
        'axes.edgecolor': t['spine'],
        'axes.labelcolor': t['label'],
        'xtick.color': t['tick'],
        'ytick.color': t['tick'],
        'text.color': t['text'],
        'grid.color': t['grid'],
        'grid.alpha': 0.35,
        'legend.facecolor': t['legend_face'],
        'legend.edgecolor': t['legend_edge'],
        'savefig.facecolor': t['figure'],
        'axes.grid': False,
    })


def create_matplotlib_figure(*args, **kwargs):
    """Create a Figure with the current GUI theme background."""
    from matplotlib.figure import Figure

    t = matplotlib_theme_tokens()
    kwargs.setdefault('facecolor', t['figure'])
    fig = Figure(*args, **kwargs)
    apply_matplotlib_figure_theme(fig, t=t)
    return fig


def _rgba_luminance(color) -> float:
    """Relative luminance in 0-1 (sRGB, Rec. 709)."""
    try:
        from matplotlib.colors import to_rgba
        r, g, b, _a = to_rgba(color)
    except Exception:
        return 0.5
    return 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)


def _low_contrast_on_background(color, background, *, min_delta: float = 0.30) -> bool:
    """True when *color* would wash out against *background* (dark-on-dark / light-on-light)."""
    try:
        return abs(_rgba_luminance(color) - _rgba_luminance(background)) < min_delta
    except Exception:
        return False


def apply_matplotlib_axes_theme(ax, *, dark: Optional[bool] = None, t: Optional[dict] = None) -> None:
    """Style one axes for the current GUI theme."""
    if t is None:
        t = matplotlib_theme_tokens(dark)
    ax.set_facecolor(t['axes'])
    ax.tick_params(axis='both', colors=t['tick'])
    ax.xaxis.label.set_color(t['label'])
    ax.yaxis.label.set_color(t['label'])
    title = ax.title
    if title is not None:
        title.set_color(t['title'])
    for spine in ax.spines.values():
        spine.set_color(t['spine'])
    legend = ax.get_legend()
    if legend is not None:
        frame = legend.get_frame()
        if frame is not None:
            frame.set_facecolor(t['legend_face'])
            frame.set_edgecolor(t['legend_edge'])
        for text in legend.get_texts():
            text.set_color(t['text'])
        legend_title = legend.get_title()
        if legend_title is not None:
            legend_title.set_color(t['text'])
    bg = t['axes']
    for text in list(getattr(ax, 'texts', []) or []):
        try:
            if _low_contrast_on_background(text.get_color(), bg):
                text.set_color(t['text'])
        except Exception:
            pass
    for line in list(getattr(ax, 'lines', []) or []):
        try:
            if str(line.get_linestyle()) not in ('--', ':', '-.', 'dashed', 'dotted', 'dashdot'):
                continue
            # Data series (td-AUC / Cal. Horizon External uses '-.' with markers)
            # must keep their user-chosen color; only bare reference lines are adjusted.
            marker = line.get_marker()
            if marker not in (None, 'None', 'none', ''):
                continue
            if _low_contrast_on_background(line.get_color(), bg):
                line.set_color(t['tick'])
        except Exception:
            pass
    for table in list(getattr(ax, 'tables', []) or []):
        try:
            cells = table.get_celld()
        except Exception:
            continue
        for cell in cells.values():
            try:
                txt = cell.get_text()
                if txt is not None and _low_contrast_on_background(txt.get_color(), bg):
                    txt.set_color(t['text'])
                fc = cell.get_facecolor()
                if _low_contrast_on_background(fc, bg, min_delta=0.18):
                    cell.set_facecolor(t['axes'])
                    cell.set_edgecolor(t['spine'])
            except Exception:
                pass


def apply_matplotlib_figure_theme(fig, *, dark: Optional[bool] = None, t: Optional[dict] = None) -> None:
    """Style a figure and all of its axes for the current GUI theme."""
    if t is None:
        t = matplotlib_theme_tokens(dark)
    fig.patch.set_facecolor(t['figure'])
    for text in list(getattr(fig, 'texts', []) or []):
        try:
            if _low_contrast_on_background(text.get_color(), t['figure']):
                text.set_color(t['text'])
        except Exception:
            pass
    for ax in fig.get_axes():
        apply_matplotlib_axes_theme(ax, t=t)


def matplotlib_canvas_stylesheet(dark: Optional[bool] = None) -> str:
    """Qt stylesheet for FigureCanvas widgets."""
    t = matplotlib_theme_tokens(dark)
    return f"background-color: {t['canvas']};"


def apply_app_theme(app: QApplication, dark: bool = False) -> None:
    """Apply light or dark theme to the whole application."""
    set_dark_mode(dark)
    tokens = DARK_TOKENS if dark else LIGHT_TOKENS
    app.setStyle('Fusion')
    app.setPalette(_build_palette(tokens))
    app.setStyleSheet(get_app_stylesheet(dark=dark))
    configure_matplotlib_theme(dark)
    for widget in app.allWidgets():
        if isinstance(widget, ToggleSwitch):
            widget.update()


INFO_BUTTON_SIZE = 22


def reparent_widget(widget, new_parent) -> None:
    """Move a widget to a new parent without a brief top-level window.

    Qt treats a visible widget with no parent as its own window. ``setParent``
    unparents first, so reparenting a *shown* card flashes a small page.
    Hide, then reparent, then the caller can show it again.
    """
    if widget is None:
        return
    widget.hide()
    parent = widget.parentWidget() if hasattr(widget, 'parentWidget') else None
    if parent is not None:
        layout = parent.layout() if hasattr(parent, 'layout') else None
        if layout is not None:
            layout.removeWidget(widget)
    widget.setParent(new_parent)


def create_info_button(on_click=None) -> QPushButton:
    """Standard circular info button (25x25) using global InfoButton QSS."""
    btn = QPushButton('i')
    btn.setObjectName('InfoButton')
    btn.setFixedSize(INFO_BUTTON_SIZE, INFO_BUTTON_SIZE)
    btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    btn.setCursor(Qt.PointingHandCursor)
    if on_click is not None:
        btn.clicked.connect(on_click)
    return btn


def create_config_button(text: str = 'More Configs...', on_click=None, width: Optional[int] = None, height: int = 35) -> QPushButton:
    """Secondary-styled config expander button."""
    btn = QPushButton(text)
    btn.setObjectName('ConfigButton')
    if width is None:
        font = QFont(btn.font())
        font.setPointSize(11)
        font.setBold(True)
        btn.setFont(font)
        fm = QFontMetrics(font)
        longest = max(
            fm.horizontalAdvance('More Configs...'),
            fm.horizontalAdvance('Less Configs...'),
        )
        width = max(130, longest + 24)
    btn.setFixedSize(width, height)
    if on_click is not None:
        btn.clicked.connect(on_click)
    return btn


class ToggleSwitch(QPushButton):
    """Animated pill toggle switch (drop-in replacement for QCheckBox in method rows)."""

    _THUMB_OFF = 3.0
    _THUMB_ON = 25.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('ToggleSwitch')
        self.setCheckable(True)
        self.setFixedSize(44, 22)
        self._thumb_position = self._THUMB_OFF
        self._thumb_anim = None
        self._sync_thumb_position(animate=False)

    @pyqtProperty(float)
    def thumb_position(self):
        return self._thumb_position

    @thumb_position.setter
    def thumb_position(self, pos):
        self._thumb_position = pos
        self.update()

    def setChecked(self, checked):
        super().setChecked(checked)
        self._sync_thumb_position(animate=False)

    def setCheckState(self, state):
        self.setChecked(state == Qt.Checked)

    def _sync_thumb_position(self, animate=False):
        end = self._THUMB_ON if self.isChecked() else self._THUMB_OFF
        if animate:
            anim = QPropertyAnimation(self, b'thumb_position', self)
            anim.setDuration(120)
            anim.setEndValue(end)
            self._thumb_anim = anim
            anim.start()
        else:
            self._thumb_position = end
            self.update()

    def nextCheckState(self):
        super().setChecked(not self.isChecked())
        self._sync_thumb_position(animate=True)

    def _track_colors(self):
        tokens = DARK_TOKENS if is_dark_mode() else LIGHT_TOKENS
        if not self.isEnabled():
            key = 'toggle_disabled_on' if self.isChecked() else 'toggle_disabled_off'
            return QColor(tokens[key])
        key = 'toggle_on' if self.isChecked() else 'toggle_off'
        return QColor(tokens[key])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        tokens = DARK_TOKENS if is_dark_mode() else LIGHT_TOKENS
        painter.setBrush(self._track_colors())
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, self.width(), self.height(), 11, 11)
        thumb_key = 'toggle_thumb_disabled' if not self.isEnabled() else 'toggle_thumb'
        painter.setBrush(QColor(tokens[thumb_key]))
        painter.drawEllipse(QRectF(self._thumb_position, 3, 16, 16))


def create_method_toggle_row(
    name: str,
    *,
    font_family: str = 'Arial',
    font_point_size: int = 9,
    font_size_pt: int = 10,
    label_style=None,
    disabled: bool = False,
):
    """Build toggle + method name label row; returns (toggle, label, container_widget)."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    toggle = ToggleSwitch()
    layout.addWidget(toggle, 0, Qt.AlignVCenter)

    label = QLabel(name)
    label.setObjectName('MethodNameDisabled' if disabled else 'MethodName')
    label.setFont(QFont(font_family, font_point_size, QFont.Bold))
    if label_style:
        label.setStyleSheet(label_style)
    layout.addWidget(label, 1, Qt.AlignVCenter)

    return toggle, label, row


def create_method_row_with_info(
    name: str,
    on_info_click=None,
    *,
    font_family: str = 'Arial',
    font_point_size: int = 8,
    disabled: bool = False,
):
    """Toggle + method label + fixed info button in one row (info always visible)."""
    row = QWidget()
    row.setObjectName('MethodRow')
    row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    toggle = ToggleSwitch()
    layout.addWidget(toggle, 0, Qt.AlignVCenter)

    label = QLabel(name)
    label.setObjectName('MethodNameDisabled' if disabled else 'MethodName')
    label.setFont(QFont(font_family, font_point_size, QFont.Bold))
    label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    layout.addWidget(label, 1, Qt.AlignVCenter)

    info_btn = create_info_button(on_info_click)
    layout.addWidget(info_btn, 0, Qt.AlignVCenter | Qt.AlignRight)

    return toggle, label, info_btn, row


class ComboPopupItemDelegate(QStyledItemDelegate):
    """Paint combo dropdown rows with reliable hover highlight (QSS ::item:hover is unreliable on Windows)."""

    def __init__(self, parent=None, tokens=None):
        super().__init__(parent)
        self._tokens = dict(tokens or LIGHT_TOKENS)

    def update_tokens(self, tokens: dict) -> None:
        self._tokens = dict(tokens)

    def _is_hovered(self, option, index) -> bool:
        if bool(option.state & QStyle.State_MouseOver):
            return True
        view = option.widget
        if view is None:
            return False
        hover_row = getattr(view, '_hover_row', -1)
        return hover_row >= 0 and index.row() == hover_row

    def paint(self, painter, option, index):
        tokens = self._tokens
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)

        hovered = self._is_hovered(opt, index)
        selected = bool(opt.state & QStyle.State_Selected)

        if selected:
            bg = QColor(tokens['accent'])
            fg = QColor(tokens['combo_selection_text'])
        elif hovered:
            bg = QColor(tokens['combo_item_hover_bg'])
            fg = QColor(tokens.get('combo_item_hover_text', tokens['input_text']))
        else:
            bg = QColor(tokens['combo_popup_bg'])
            fg = QColor(tokens['input_text'])

        painter.save()
        painter.fillRect(option.rect, bg)
        painter.setPen(fg)
        painter.setFont(opt.font)
        text_rect = option.rect.adjusted(12, 4, -12, -4)
        text = str(index.data(Qt.DisplayRole) or '')
        painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, text)
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(max(option.rect.width(), 120), 32)


class _ComboPopupHoverHelper(QObject):
    """Track hovered row for combo popup when Qt does not set State_MouseOver."""

    def __init__(self, view):
        super().__init__(view)
        self._view = view
        self._hover_row = -1

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.MouseMove, QEvent.HoverMove):
            idx = self._view.indexAt(event.pos())
            self._set_hover_row(idx.row() if idx.isValid() else -1)
        elif event.type() in (QEvent.Leave, QEvent.HoverLeave, QEvent.MouseButtonPress):
            self._set_hover_row(-1)
        return False

    def _set_hover_row(self, row: int) -> None:
        if row == self._hover_row:
            return
        model = self._view.model()
        if model is None:
            return
        old_row = self._hover_row
        self._hover_row = row
        self._view._hover_row = row
        if old_row >= 0:
            self._view.update(model.index(old_row, 0))
        if row >= 0:
            self._view.update(model.index(row, 0))


def style_combo_popup_view(combo: QComboBox, dark: Optional[bool] = None) -> None:
    """Apply theme colors to a QComboBox dropdown (delegate paints hover reliably)."""
    if combo is None:
        return
    if dark is None:
        dark = is_dark_mode()
    tokens = DARK_TOKENS if dark else LIGHT_TOKENS
    view = combo.view()
    if view is None:
        return

    view.setMouseTracking(True)
    view.setAttribute(Qt.WA_Hover, True)
    viewport = view.viewport()
    if viewport is not None:
        viewport.setMouseTracking(True)
        viewport.setAttribute(Qt.WA_Hover, True)

    view.setStyleSheet(
        f"""
        QListView {{
            background-color: {tokens['combo_popup_bg']};
            border: 1px solid {tokens['accent']};
            outline: 0;
            padding: 2px;
        }}
        QListView::item {{
            border: none;
            background: transparent;
            min-height: 32px;
            padding: 4px 12px;
        }}
        """
    )

    delegate = getattr(combo, '_theme_popup_delegate', None)
    if not isinstance(delegate, ComboPopupItemDelegate):
        delegate = ComboPopupItemDelegate(view, tokens)
        combo._theme_popup_delegate = delegate
        view.setItemDelegate(delegate)
    else:
        delegate.update_tokens(tokens)

    hover_helper = getattr(combo, '_theme_popup_hover', None)
    if viewport is not None:
        if not isinstance(hover_helper, _ComboPopupHoverHelper):
            hover_helper = _ComboPopupHoverHelper(view)
            combo._theme_popup_hover = hover_helper
            viewport.installEventFilter(hover_helper)
        view._hover_row = -1

    palette = view.palette()
    palette.setColor(QPalette.Text, QColor(tokens['input_text']))
    palette.setColor(QPalette.Base, QColor(tokens['combo_popup_bg']))
    palette.setColor(QPalette.Highlight, QColor(tokens['accent']))
    palette.setColor(QPalette.HighlightedText, QColor(tokens['combo_selection_text']))
    view.setPalette(palette)
    view.update()


def compute_combo_popup_geometry(
    *,
    combo_top_left: QPoint,
    combo_height: int,
    popup_width: int,
    desired_height: int,
    available: QRect,
) -> QRect:
    """
    Place a combo popup fully inside ``available`` screen geometry.

    Prefer opening below the combo; if that would clip, open above. If neither
    side fits the full list, shrink to the larger free side so every visible
    slot stays on-screen (scrolls when maxVisibleItems limits the list).
    """
    width = max(1, int(popup_width))
    desired = max(1, int(desired_height))
    combo_h = max(0, int(combo_height))

    below_y = combo_top_left.y() + combo_h
    above_y = combo_top_left.y()
    space_below = max(0, available.bottom() - below_y + 1)
    space_above = max(0, above_y - available.top())

    if desired <= space_below:
        height = desired
        y = below_y
    elif desired <= space_above:
        height = desired
        y = above_y - height
    elif space_above > space_below:
        height = max(1, space_above)
        y = above_y - height
    else:
        height = max(1, space_below)
        y = below_y

    x = int(combo_top_left.x())
    if x + width - 1 > available.right():
        x = available.right() - width + 1
    if x < available.left():
        x = available.left()
    if y < available.top():
        y = available.top()
    if y + height - 1 > available.bottom():
        height = max(1, available.bottom() - y + 1)

    return QRect(x, y, width, height)


def ensure_combo_popup_height(combo: QComboBox) -> None:
    """
    Force the dropdown tall enough for its rows and keep it fully on-screen.

    Styled QComboBox popups on Windows often shrink to roughly one control-height,
    clipping later options. Bottom toolbars also need the popup flipped upward
    when there is no room below the combo.
    """
    if combo is None or combo.count() <= 0:
        return
    view = combo.view()
    if view is None:
        return
    container = view.parentWidget()
    if container is None or not container.isVisible():
        return

    row_h = view.sizeHintForRow(0)
    if row_h < 28:
        row_h = 32
    visible = min(combo.count(), max(1, combo.maxVisibleItems()))
    list_h = visible * row_h + 6  # list padding
    frame = container.frameWidth() * 2 if hasattr(container, 'frameWidth') else 2
    desired_h = list_h + frame
    popup_w = max(container.width(), combo.width())

    screen = QApplication.screenAt(combo.mapToGlobal(combo.rect().center()))
    if screen is None:
        screen = QApplication.primaryScreen()
    if screen is not None:
        geo = compute_combo_popup_geometry(
            combo_top_left=combo.mapToGlobal(QPoint(0, 0)),
            combo_height=combo.height(),
            popup_width=popup_w,
            desired_height=desired_h,
            available=screen.availableGeometry(),
        )
        container_h = geo.height()
        list_fit = max(row_h, container_h - frame)
        view.setMinimumHeight(min(list_h, list_fit))
        view.setMaximumHeight(list_fit)
        container.setMinimumHeight(container_h)
        container.setMaximumHeight(container_h)
        container.setGeometry(geo)
        view.resize(max(view.width(), geo.width()), list_fit)
        return

    view.setMinimumHeight(list_h)
    view.setMaximumHeight(16777215)
    container.setMinimumHeight(desired_h)
    container.setMaximumHeight(16777215)
    container.resize(popup_w, desired_h)
    view.resize(view.width(), list_h)


def install_combo_popup_theme(combo: QComboBox) -> None:
    """Install themed combo popup; re-apply styling every time the dropdown opens."""
    if combo is None:
        return
    if combo.maxVisibleItems() < 8:
        combo.setMaxVisibleItems(12)
    if not getattr(combo, '_theme_popup_hooked', False):
        original_show = combo.showPopup

        def show_popup():
            style_combo_popup_view(combo)
            original_show()
            # Geometry is final only after the popup is shown.
            QTimer.singleShot(0, lambda c=combo: ensure_combo_popup_height(c))

        combo.showPopup = show_popup
        combo._theme_popup_hooked = True
    style_combo_popup_view(combo)
