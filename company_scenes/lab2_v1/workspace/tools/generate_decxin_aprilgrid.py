#!/usr/bin/env python3
"""Generate an exact-size printable Kalibr AprilGrid, without network access."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def marker(dictionary, tag, size=10):
    """Kalibr's standard 36h11 tags: two-cell border, rotation=2."""
    if hasattr(cv2.aruco, 'generateImageMarker'):
        image = cv2.aruco.generateImageMarker(dictionary, tag, size, borderBits=2)
    else:
        image = cv2.aruco.drawMarker(dictionary, tag, size, borderBits=2)
    return np.rot90(image, 2)


def detector_parameters(border=2):
    factory = getattr(cv2.aruco, 'DetectorParameters_create', None)
    parameters = factory() if factory else cv2.aruco.DetectorParameters()
    parameters.markerBorderBits = border
    return parameters


def detect(image, dictionary, parameters):
    if hasattr(cv2.aruco, 'ArucoDetector'):
        return cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(image)
    return cv2.aruco.detectMarkers(image, dictionary, parameters=parameters)


def generate(output, paper='a3'):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.units import mm

    output.mkdir(parents=True, exist_ok=True)
    width, height, tag_mm = {'a3': (297, 420, 35), 'a4': (210, 297, 25)}[paper]
    cols = rows = 6
    ratio = .3
    gap = tag_mm * ratio
    pitch = tag_mm + gap
    extent = cols * tag_mm + (cols - 1) * gap
    x0, y0 = (width - extent) / 2, (height - extent) / 2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # 254 dpi gives exactly ten pixels/mm, including all cell/gap dimensions.
    scale = 10
    raster = np.full((height * scale, width * scale), 255, np.uint8)
    pdf_path = output / 'aprilgrid.pdf'
    canvas = Canvas(str(pdf_path), pagesize=(width * mm, height * mm), invariant=1)
    canvas.setTitle(f'DECXIN Kalibr AprilGrid 6x6 {tag_mm} mm')
    canvas.setFillColorRGB(0, 0, 0)

    def black_rect(x, y, w, h):
        canvas.rect(x * mm, y * mm, w * mm, h * mm, stroke=0, fill=1)
        xa, xb = round(x * scale), round((x + w) * scale)
        ya, yb = round((height - y - h) * scale), round((height - y) * scale)
        raster[ya:yb, xa:xb] = 0

    boxes = {}
    for row in range(rows):
        for col in range(cols):
            tag = row * cols + col
            x, y = x0 + col * pitch, y0 + row * pitch
            cells = marker(dictionary, tag)
            cell = tag_mm / 10
            for r, c in zip(*np.where(cells == 0)):
                black_rect(x + c * cell, y + (9 - r) * cell, cell, cell)
            # The official generator adds these symmetric corner squares.
            for cx, cy in [(x-gap, y-gap), (x+tag_mm, y-gap),
                           (x+tag_mm, y+tag_mm), (x-gap, y+tag_mm)]:
                black_rect(cx, cy, gap, gap)
            boxes[str(tag)] = [round(x*scale), round((height-y-tag_mm)*scale),
                                tag_mm*scale, tag_mm*scale]
    canvas.setFont('Helvetica', 10)
    canvas.drawCentredString(width*mm/2, (height-13)*mm,
        f'Kalibr AprilGrid 36h11 | 6 x 6 | tag {tag_mm} mm | gap {gap:g} mm')
    canvas.drawCentredString(width*mm/2, (height-19)*mm,
        'Print Actual size / 100%; disable Fit to page. Measure a black tag edge.')
    ruler_x, ruler_y = (width-100)/2, 20
    canvas.setLineWidth(.2*mm)
    canvas.line(ruler_x*mm, ruler_y*mm, (ruler_x+100)*mm, ruler_y*mm)
    for x in [ruler_x, ruler_x+100]:
        canvas.line(x*mm, (ruler_y-2)*mm, x*mm, (ruler_y+2)*mm)
    canvas.drawCentredString(width*mm/2, 14*mm, '100 mm between ruler ticks')
    canvas.save()
    corners, ids, _ = detect(raster, dictionary, detector_parameters())
    detected = sorted(int(tag) for tag in ids.flatten()) if ids is not None else []
    if detected != list(range(cols*rows)):
        raise ValueError(f'Round-trip detection failed: {detected}')
    # Check orientation as well as IDs against the model used by stereo fitting.
    for tag, found in zip(ids.flatten(), corners):
        x, y, side, _ = boxes[str(int(tag))]
        expected = np.array([[x+side-1,y+side-1], [x,y+side-1],
                             [x,y], [x+side-1,y]], float)
        if not np.allclose(found.reshape(4, 2), expected, atol=1.1):
            raise ValueError(f'Corner orientation mismatch for tag {tag}')
    image_path = output / 'aprilgrid.png'
    if not cv2.imwrite(str(image_path), raster):
        raise OSError(f'Cannot write {image_path}')
    target = {'target_type': 'aprilgrid', 'tagCols': cols, 'tagRows': rows,
              'tagSize': tag_mm/1000, 'tagSpacing': ratio}
    (output/'aprilgrid.yaml').write_text(
        '# Nominal print dimensions: verify the printed tag edge before metric calibration.\n'
        + yaml.safe_dump(target, sort_keys=False))
    metadata = {'family': 'tag36h11', 'black_border_bits': 2,
        'tag_columns': cols, 'tag_rows': rows, 'tag_size_m': tag_mm/1000,
        'tag_spacing_ratio': ratio, 'tag_size_basis': 'Nominal PDF size; printed size must be measured',
        'physical_size_verified': False, 'medium': 'printed rigid flat board',
        'paper': paper.upper(), 'paper_size_mm': [width, height],
        'grid_extent_mm': [extent, extent], 'grid_with_corner_squares_mm': [extent+2*gap]*2,
        'raster_pixels_per_mm': scale, 'raster_dpi': 254,
        'id_order': '0 at bottom left; increasing left-to-right, then upwards',
        'tag_pixel_rectangles': boxes, 'verified_detected_ids': detected,
        'corner_orientation_verified': True,
        'official_generator_url': 'https://github.com/ethz-asl/kalibr/blob/master/aslam_offline_calibration/kalibr/python/kalibr_create_target_pdf',
        'pdf_sha256': hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        'pixel_image_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest()}
    (output/'target.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--paper', choices=['a3', 'a4'], default='a3')
    args = parser.parse_args()
    target = generate(args.output.expanduser().resolve(), args.paper)
    print(json.dumps({key: target[key] for key in ['paper', 'tag_size_m',
        'physical_size_verified', 'verified_detected_ids', 'corner_orientation_verified']}, indent=2))


if __name__ == '__main__':
    main()
