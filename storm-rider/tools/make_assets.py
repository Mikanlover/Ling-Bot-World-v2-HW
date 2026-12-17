"""Builds assets/ from the engine's example images (needs opencv-python-headless and the engine repo).

    python tools/make_assets.py ../examples

dragon_*.png: rider's view cut out of examples/05 with traced outlines and GrabCut, in three layers.
lake.jpg: examples/03, the stand-in photoreal landscape for the local fake feed.
"""
import os
import sys

import cv2
import numpy as np

EX, OUT = sys.argv[1], os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
img = cv2.imread(f"{EX}/05/image.jpg")
H, W = img.shape[:2]

BODY = [(600, 384), (612, 374), (645, 371), (684, 378), (692, 392), (684, 408), (690, 470), (700, 535), (715, 580), (735, 596), (728, 590), (745, 552), (795, 540), (850, 580), (888, 628), (990, 719), (318, 719), (388, 650), (420, 608), (438, 570), (490, 553), (528, 560), (546, 600), (575, 600), (590, 545), (598, 470), (606, 408)]
REINS = [[(613, 402), (600, 440), (585, 468), (556, 495), (538, 525), (532, 560), (526, 590)],
         [(679, 402), (692, 440), (706, 480), (716, 520), (735, 555), (752, 580)]]
# jungle that shows between reins, neck and gloves
HOLES = [
    [(612, 420), (609, 440), (605, 460), (602, 500), (596, 530), (590, 552), (577, 578), (572, 592), (566, 610), (551, 635), (547, 645), (532, 633), (545, 612), (546, 600), (540, 588), (542, 560), (543, 530), (552, 512), (568, 497), (583, 478), (597, 456), (606, 436)],
    [(681, 432), (684, 455), (688, 480), (693, 512), (697, 540), (700, 556), (710, 571), (718, 578), (722, 598), (732, 613), (744, 634), (758, 640), (768, 634), (748, 622), (735, 608), (729, 594), (738, 582), (728, 565), (719, 545), (714, 520), (707, 495), (699, 473), (688, 453)],
    [(692, 385), (690, 400), (687, 412), (689, 430), (697, 447), (706, 465), (713, 485), (720, 510), (728, 533), (738, 550), (750, 563), (757, 552), (757, 380)],
    [(596, 380), (599, 399), (610, 402), (614, 404), (607, 428), (598, 446), (587, 461), (574, 474), (557, 490), (544, 505), (535, 520), (531, 545), (526, 562), (519, 566), (505, 552), (505, 380)],
    [(498, 658), (528, 642), (545, 655), (538, 660), (500, 672)]]
LEFT = [(0, 419), (40, 425), (80, 436), (84, 410), (95, 392), (118, 370), (116, 350), (113, 338), (122, 330), (135, 322), (165, 320), (148, 326), (136, 335), (136, 352), (146, 378), (158, 404), (180, 434), (203, 452), (212, 480), (230, 508), (262, 536), (290, 562), (330, 590), (368, 618), (402, 641), (470, 690), (470, 719), (0, 719)]
RIGHT = [(1279, 369), (1240, 377), (1210, 388), (1201, 384), (1200, 372), (1188, 356), (1172, 342), (1160, 332), (1172, 318), (1168, 305), (1155, 296), (1140, 288), (1102, 287), (1130, 291), (1143, 300), (1138, 315), (1135, 335), (1125, 370), (1112, 395), (1085, 420), (1074, 440), (1062, 470), (1040, 495), (1000, 535), (960, 568), (920, 598), (884, 622), (810, 690), (810, 719), (1279, 719)]


def kernel(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def fill(poly):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(poly)], 255)
    return m


def border_safe(op, m, r):
    return op(cv2.copyMakeBorder(m, 60, 60, 60, 60, cv2.BORDER_REPLICATE), kernel(r))[60:-60, 60:-60]


def body_mask():
    m = fill(BODY)
    g = np.full((H, W), cv2.GC_BGD, np.uint8)
    g[border_safe(cv2.dilate, m, 7) > 0] = cv2.GC_PR_BGD
    g[m > 0] = cv2.GC_PR_FGD
    for r in REINS:
        cv2.polylines(g, [np.array(r)], False, cv2.GC_PR_FGD, 11)
    g[border_safe(cv2.erode, m, 9) > 0] = cv2.GC_FGD
    for r in REINS:
        cv2.polylines(g, [np.array(r)], False, cv2.GC_FGD, 5)
    for h in HOLES:
        g[fill(h) > 0] = cv2.GC_BGD
    cv2.grabCut(img, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    a = np.where((g == 1) | (g == 3), 255, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(a)
    for i in range(1, n):
        if st[i, 4] < 1500:
            a[lab == i] = 0
    return a


def save(name, mask, rgb, soft):
    inner = border_safe(cv2.erode, mask, 1)
    # spread inside colours outwards so no jungle colour bleeds through the soft edge
    solid = border_safe(cv2.erode, mask, 2) == 0
    near = (border_safe(cv2.dilate, mask, 8) > 0) & solid
    rgb = cv2.inpaint(rgb, near.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    a = cv2.GaussianBlur(inner, (0, 0), soft)
    cv2.imwrite(f"{OUT}/{name}.png", np.dstack([rgb, a]))


body = body_mask()
behind = img.copy()                            # wings continue under the arms, so they can move
arms = border_safe(cv2.dilate, body, 4)
behind = cv2.inpaint(behind, ((arms > 0) & ((fill(LEFT) | fill(RIGHT)) > 0)).astype(np.uint8), 5, cv2.INPAINT_TELEA)
save("dragon_body", body, img, .8)
save("dragon_left", fill(LEFT), behind, 1.6)
save("dragon_right", fill(RIGHT), behind, 1.6)

lake = cv2.imread(f"{EX}/03/image.jpg")
cv2.imwrite(f"{OUT}/lake.jpg", cv2.resize(lake, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
