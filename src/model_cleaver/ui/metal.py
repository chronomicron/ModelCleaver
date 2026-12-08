"""Small reusable Qt frame with custom-painted rivet and bevel details for the metallic
application theme. Painting is local to the widget and does not query hardware or own
application state.
Entry point: `RivetedFrame`; used by the console and main-window frame surfaces.
Version history: see Git history for this file."""

from PySide6.QtCore import QPointF
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QFrame


class RivetedFrame(QFrame):
    """A QFrame with a few understated metallic corner fasteners."""

    def __init__(self, corners: tuple[str, ...] = ("top_left", "top_right"), parent=None) -> None:
        super().__init__(parent)
        self._corners = corners

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        inset = 10.0
        points = {
            "top_left": QPointF(inset, inset),
            "top_right": QPointF(self.width() - inset, inset),
            "bottom_left": QPointF(inset, self.height() - inset),
            "bottom_right": QPointF(self.width() - inset, self.height() - inset),
        }
        for corner in self._corners:
            center = points.get(corner)
            if center is None:
                continue
            gradient = QLinearGradient(center.x() - 3, center.y() - 3, center.x() + 3, center.y() + 3)
            gradient.setColorAt(0.0, QColor("#b6c1c2"))
            gradient.setColorAt(0.5, QColor("#566267"))
            gradient.setColorAt(1.0, QColor("#263034"))
            painter.setBrush(QBrush(gradient))
            painter.setPen(QPen(QColor("#98a4a6"), 0.8))
            painter.drawEllipse(center, 3.2, 3.2)
            painter.setPen(QPen(QColor("#354145"), 0.8))
            painter.drawLine(center.x() - 1.2, center.y(), center.x() + 1.2, center.y())
        painter.end()
