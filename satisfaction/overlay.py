"""Drawing: coloured face boxes with labels, and the summary panel in the top-right corner."""

import cv2

# BGR colours (OpenCV order)
BOX_COLORS = {
    "Satisfied": (0, 200, 0),         # green
    "Neutral": (0, 165, 255),         # orange
    "Dissatisfied": (0, 0, 255),      # red
    "Unknown": (160, 160, 160),       # grey: still working it out
}
TEXT_COLORS = {
    "Satisfied": (0, 255, 0),
    "Neutral": (0, 215, 255),
    "Dissatisfied": (60, 60, 255),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_faces(frame, faces):
    """`faces` is a list of (id_or_None, box, status)."""
    for person_id, (x1, y1, x2, y2), status in faces:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        color = BOX_COLORS[status]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        name = "ID ?" if person_id is None else f"ID {person_id}"
        label = f"{name} | {'Analyzing' if status == 'Unknown' else status}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 8       # put the label below the box if there is no room above
        cv2.rectangle(frame, (x1, ty - th - 5), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(frame, label, (x1 + 4, ty), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_summary(frame, camera_id, counts, unique):
    """Semi-transparent live-count panel anchored in the top-right corner."""
    lines = [
        (camera_id, (255, 255, 255)),
        (f"Customers now: {counts['total']}", (255, 255, 255)),
        (f"Unique seen: {unique}", (255, 255, 255)),
        (f"Satisfied: {counts['Satisfied']}", TEXT_COLORS["Satisfied"]),
        (f"Neutral: {counts['Neutral']}", TEXT_COLORS["Neutral"]),
        (f"Dissatisfied: {counts['Dissatisfied']}", TEXT_COLORS["Dissatisfied"]),
    ]
    scale, thick, pad, gap = 0.6, 2, 10, 8
    sizes = [cv2.getTextSize(text, FONT, scale, thick)[0] for text, _ in lines]
    box_w = max(s[0] for s in sizes) + 2 * pad
    line_h = max(s[1] for s in sizes) + gap
    x2 = frame.shape[1] - 10
    x1, y1, y2 = x2 - box_w, 10, 10 + line_h * len(lines) + pad

    shade = frame.copy()                                       # blend a dark rectangle for the see-through look
    cv2.rectangle(shade, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(shade, 0.6, frame, 0.4, 0, frame)

    y = y1 + pad + sizes[0][1]
    for text, color in lines:
        cv2.putText(frame, text, (x1 + pad, y), FONT, scale, color, thick, cv2.LINE_AA)
        y += line_h
