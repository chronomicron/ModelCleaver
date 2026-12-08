"""Reusable explanatory placeholders for workflow areas that do not yet have dedicated
implementations. These pages describe current/planned scope and do not perform model
planning, optimization campaigns, or benchmark analysis.
Entry point: `WorkflowPage`; instantiated by `MainWindow` for placeholder workflow areas.
Version history: see Git history for this file."""

from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class WorkflowPage(QWidget):
    def __init__(
        self,
        heading: str,
        description: str,
        cards: list[tuple[str, str]],
        comparison: bool = False,
    ) -> None:
        super().__init__()
        self.setObjectName("workflowPage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 4, 5, 4)
        layout.setSpacing(12)

        intro = QFrame()
        intro.setObjectName("workflowIntro")
        intro_layout = QVBoxLayout(intro)
        intro_layout.setContentsMargins(17, 14, 17, 14)
        label = QLabel(heading.upper())
        label.setObjectName("workflowHeading")
        body = QLabel(description)
        body.setObjectName("workflowDescription")
        body.setWordWrap(True)
        intro_layout.addWidget(label)
        intro_layout.addWidget(body)
        layout.addWidget(intro)

        if comparison:
            comparison_row = QHBoxLayout()
            comparison_row.setSpacing(10)
            comparison_row.addWidget(self._comparison_card("BASELINE", "Current model and settings"))
            comparison_row.addWidget(self._comparison_card("BEST VALIDATED", "Optimized candidate"))
            layout.addLayout(comparison_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for index, (title, text) in enumerate(cards):
            card = QFrame()
            card.setObjectName("workflowCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(15, 13, 15, 13)
            title_label = QLabel(title.upper())
            title_label.setObjectName("workflowCardTitle")
            text_label = QLabel(text)
            text_label.setObjectName("workflowCardText")
            text_label.setWordWrap(True)
            card_layout.addWidget(title_label)
            card_layout.addWidget(text_label)
            card_layout.addStretch(1)
            grid.addWidget(card, index // 2, index % 2)
        layout.addLayout(grid)
        layout.addStretch(1)

    @staticmethod
    def _comparison_card(title: str, description: str) -> QWidget:
        card = QFrame()
        card.setObjectName("comparisonCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(15, 13, 15, 13)
        heading = QLabel(title)
        heading.setObjectName("comparisonTitle")
        subheading = QLabel(description)
        subheading.setObjectName("comparisonSubtitle")
        subheading.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(subheading)
        for metric in ("Artifact / format: pending run", "Peak memory: pending run", "Speed / quality: pending run"):
            item = QLabel(f"—  {metric}")
            item.setObjectName("comparisonMetric")
            layout.addWidget(item)
        layout.addStretch(1)
        return card

