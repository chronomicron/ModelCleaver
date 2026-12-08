"""Shared Qt stylesheet for the graphite, metal, and teal visual system. Centralizes
presentation rules only; widget structure and behavior belong to the owning UI modules.
Entry point: `APP_STYLE`; applied once by `ui.app.run()` to the QApplication.
Version history: see Git history for this file."""


APP_STYLE = r"""
QWidget {
    color: #d8e3e5;
    background-color: #171d20;
    font-family: "DejaVu Sans", "Noto Sans", sans-serif;
    font-size: 10pt;
}
QMainWindow, QWidget#appRoot { background: #111719; }
QFrame#topChrome, QFrame#contentFrame, QFrame#planPanel, QFrame#runConsole {
    border: 1px solid #536166;
    border-top-color: #89979a;
    border-left-color: #687679;
    border-radius: 8px;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #30393d, stop:0.08 #232b2f, stop:0.5 #1d2528, stop:1 #151b1e);
}
QFrame#topChrome { border-bottom-color: #0d1214; }
QFrame#contentFrame { background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #293236, stop:1 #1b2225); }
QFrame#pageHeader, QFrame#workflowIntro, QFrame#workflowCard, QFrame#comparisonCard {
    border: 1px solid #465459;
    border-top-color: #748287;
    border-left-color: #5a686d;
    border-radius: 6px;
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #293337, stop:1 #1b2326);
}
QFrame#workflowCard, QFrame#comparisonCard { min-height: 94px; }
QLabel#brandMark { color: #49d5d0; font-size: 27pt; font-weight: 700; }
QLabel#appTitle { color: #edf4f4; font-size: 15pt; font-weight: 700; letter-spacing: 1px; }
QLabel#appSubtitle, QLabel#sectionEyebrow { color: #82a0a3; font-size: 8pt; font-weight: 700; letter-spacing: 1.3px; }
QLabel#readyBadge, QLabel#consoleState { color: #66d9cb; font-family: "DejaVu Sans Mono", monospace; font-weight: 700; }
QToolButton#menuButton {
    color: #c8d4d6; background: transparent; border: 1px solid transparent;
    border-radius: 4px; padding: 6px 9px;
}
QToolButton#menuButton:hover, QToolButton#menuButton:checked {
    color: #f2ad6b; background: #343a38; border-color: #697575;
}
QMenu { background: #20282b; border: 1px solid #647277; padding: 5px; }
QMenu::item { padding: 7px 22px; border-radius: 3px; }
QMenu::item:selected { color: #111719; background: #49d5d0; }
QScrollArea#navScroll { background: transparent; border: none; }
QWidget#navHolder { background: transparent; }
QPushButton#navTile {
    color: #b9c7c9; text-align: center; font-size: 9pt; font-weight: 600;
    border: 1px solid #4b575b; border-top-color: #768286; border-left-color: #68767a;
    border-radius: 7px;
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #30393d, stop:0.15 #262e31, stop:1 #1b2225);
    padding: 9px 5px;
}
QPushButton#navTile:hover { border-color: #48b9b5; color: #e8f3f3; }
QPushButton#navTile:checked {
    color: #201811; font-weight: 700; border-color: #f2a462; border-top-color: #ffd29b;
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #f6b26f, stop:0.45 #db8548, stop:1 #a94f32);
}
QLabel#navNote { color: #819194; font-size: 8pt; padding: 6px 3px; }
QLabel#pageHeading { color: #eff5f5; font-size: 16pt; font-weight: 700; }
QLabel#pageSubtitle { color: #9aabad; font-size: 9pt; }
QLabel#planTitle, QLabel#consoleTitle { color: #54d4ce; font-weight: 700; letter-spacing: 1px; }
QLabel#planIntro, QLabel#workflowDescription, QLabel#comparisonSubtitle { color: #aebbbc; }
QLabel#stepBadge {
    min-width: 25px; max-width: 25px; min-height: 25px; max-height: 25px;
    color: #64ddd4; font-family: "DejaVu Sans Mono", monospace; font-weight: 700;
    border: 1px solid #46bdb7; border-radius: 5px; background: #1e3031;
}
QLabel#stepText { color: #d3dddd; font-size: 9pt; padding-top: 2px; }
QLabel#runStatus { color: #f0b171; font-family: "DejaVu Sans Mono", monospace; font-size: 8pt; font-weight: 700; padding: 7px; border: 1px solid #75604b; border-radius: 4px; background: #302922; }
QPushButton {
    color: #d8e3e5; border: 1px solid #5a686c; border-top-color: #859196;
    border-radius: 5px; padding: 7px 10px;
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #394448, stop:1 #252e31);
}
QPushButton:hover { border-color: #54c9c4; background: #354448; }
QPushButton:pressed { background: #172022; border-color: #328b89; }
QPushButton:disabled { color: #687477; background: #252b2d; border-color: #41494b; }
QPushButton#startButton { color: #10201f; font-weight: 700; border-color: #66ded2; background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #75e3d6, stop:1 #30a9a5); }
QPushButton#startButton:disabled { color: #778482; border-color: #4a5c5d; background: #303a3c; }
QPushButton#smallAction { padding: 4px 7px; font-size: 8pt; }
QPushButton#hardwareCategory:checked {
    color: #10201f; font-weight: 700; border-color: #66ded2;
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #75e3d6, stop:1 #30a9a5);
}
QLabel#workflowHeading, QLabel#workflowCardTitle, QLabel#comparisonTitle { color: #50d2cd; font-weight: 700; letter-spacing: 0.7px; }
QLabel#workflowCardText, QLabel#comparisonMetric { color: #c1cecf; font-size: 9pt; }
QSplitter::handle { background: #465459; }
QSplitter::handle:vertical { height: 5px; }
QSplitter::handle:horizontal { width: 5px; }
QPlainTextEdit#terminalOutput {
    color: #c5dad5; background: #101719; border: 1px solid #354347; border-radius: 4px;
    selection-background-color: #286966; font-family: "DejaVu Sans Mono", "Liberation Mono", monospace; font-size: 9pt;
}
QLabel#heartbeatLabel { color: #73c7c0; font-family: "DejaVu Sans Mono", monospace; font-size: 8pt; }
QLabel#logPath, QLabel#newOutputNotice { color: #819194; font-family: "DejaVu Sans Mono", monospace; font-size: 8pt; }
QLabel#newOutputNotice { color: #f0b171; font-weight: 700; }
QTableWidget, QTableView {
    color: #d7e1e2; background: #171f22; alternate-background-color: #20292c;
    gridline-color: #3a484c; border: 1px solid #4b595d; selection-background-color: #235d5c;
}
QHeaderView::section {
    color: #62d4ce; background: #283235; border: none; border-right: 1px solid #475357;
    border-bottom: 1px solid #647277; padding: 7px; font-weight: 700;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
    color: #e0e8e9; background: #131a1c; border: 1px solid #526165; border-radius: 4px; padding: 6px;
    selection-background-color: #286966;
}
QGroupBox { color: #55d2cc; border: 1px solid #526064; border-radius: 5px; margin-top: 11px; padding-top: 8px; font-weight: 700; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #6d7c80; border-radius: 3px; background: #172022; }
QCheckBox::indicator:checked { background: #49cfc8; border-color: #80eee3; }
QScrollBar:vertical, QScrollBar:horizontal { background: #151c1e; border: 1px solid #364346; border-radius: 5px; }
QScrollBar:vertical { width: 14px; margin: 2px; }
QScrollBar:horizontal { height: 14px; margin: 2px; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: #58676b; border: 1px solid #78868a; border-radius: 4px; min-height: 24px; min-width: 24px; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: #3faaa6; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QStatusBar { color: #91a3a6; background: #151b1e; border-top: 1px solid #394649; }
"""
