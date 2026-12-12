"""Match predicted boxes to label boxes of the same frame (used by 06b and 07)."""


def label_box(annotation):
    """Label bbox [x, y, w, h] -> [x1, y1, x2, y2]"""
    x, y, w, h = annotation["bbox"]
    return [x, y, x + w, y + h]


def iou(box_a, box_b):
    """Intersection over union of two [x1, y1, x2, y2] boxes: 0 = no overlap, 1 = same box."""
    overlap_w = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    overlap_h = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    overlap = overlap_w * overlap_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return overlap / (area_a + area_b - overlap + 1e-9)


def match_boxes(pred_boxes, label_boxes, min_iou):
    """One-to-one matching, highest IoU first. Returns {pred_index: label_index}.
    Unmatched predictions are extra boxes, unmatched labels are missed players."""
    pairs = []
    for pred_index, pred_box in enumerate(pred_boxes):
        for label_index, box in enumerate(label_boxes):
            overlap = iou(pred_box, box)
            if overlap >= min_iou:
                pairs.append((overlap, pred_index, label_index))
    pairs.sort(reverse=True)

    matches = {}
    matched_labels = set()
    for overlap, pred_index, label_index in pairs:
        if pred_index in matches or label_index in matched_labels:
            continue
        matches[pred_index] = label_index
        matched_labels.add(label_index)
    return matches
