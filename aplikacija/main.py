# This is a sample Python script.
import itertools
import os

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageOps
import tkinter as tk
from tkinter import filedialog, messagebox

from pylsd2 import lsd
from scipy.spatial import distance as dist
import math


# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

class ImageCropApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Dokument skener")
        self.root.geometry("1200x800")
        self.root.resizable(False, False)
        # promenljive
        self.image = None
        self.points = []
        self.current_index = -1
        self.image_paths = []
        self.scanned_images = []
        self.scanned_names = []
        self.original_scanned_images = []
        self.sharpened_images = []  # Lista za čuvanje izoštrenih slika
        self.autocorrect_flags = []
        self.canvas_ids = []
        self.is_folder_mode = False
        self.line_id = None
        self.autocorrect_var = tk.BooleanVar(value=False)
        # UI
        self.top_frame = tk.Frame(root);
        self.top_frame.pack(pady=10)
        tk.Button(self.top_frame, text="Učitaj sliku", command=self.load_image).pack(side=tk.LEFT, padx=5)
        tk.Button(self.top_frame, text="Učitaj folder", command=self.load_folder).pack(side=tk.LEFT, padx=5)
        self.autocheck = tk.Checkbutton(self.top_frame, text="Autokorekcija", variable=self.autocorrect_var,
                                        command=self.toggle_autocorrect)
        self.save_image_btn = tk.Button(self.top_frame, text="Sačuvaj kao sliku", command=self.save_as_image)
        self.save_pdf_btn = tk.Button(self.top_frame, text="Sačuvaj kao PDF", command=self.save_as_pdf)
        self.canvas = tk.Canvas(root, width=800, height=600, bg='gray')
        self.canvas.pack()
        self.status_label = tk.Label(root, text="Nema izabranih stavki", font=("Arial", 12))
        self.status_label.pack(pady=5)
        self.label_image = tk.Label(root);
        self.label_image.pack(pady=10)
        self.btn_frame = tk.Frame(root);
        self.btn_frame.pack(pady=5)
        self.nav_frame = tk.Frame(root);
        self.nav_frame.pack(pady=5)
        self.prev_btn = tk.Button(self.nav_frame, text="Sledeće", command=self.show_previous)
        self.next_btn = tk.Button(self.nav_frame, text="Prethodno", command=self.show_next)



    #p#
    def order_points(self, pts):
        # sort the points based on their x-coordinates
        xSorted = pts[np.argsort(pts[:, 0]), :]

        # grab the left-most and right-most points from the sorted
        # x-roodinate points
        leftMost = xSorted[:2, :]
        rightMost = xSorted[2:, :]

        # now, sort the left-most coordinates according to their
        # y-coordinates so we can grab the top-left and bottom-left
        # points, respectively
        leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
        (tl, bl) = leftMost

        # now that we have the top-left coordinate, use it as an
        # anchor to calculate the Euclidean distance between the
        # top-left and right-most points; by the Pythagorean
        # theorem, the point with the largest distance will be
        # our bottom-right point

        D = dist.cdist(tl[np.newaxis], rightMost, "euclidean")[0]
        (br, tr) = rightMost[np.argsort(D)[::-1], :]

        # return the coordinates in top-left, top-right,
        # bottom-right, and bottom-left order
        return np.array([tl, tr, br, bl], dtype="float32")

    #p1#
    def get_contour(self, image):
        """
        Vraća numpi niz oblika (4, 2) koji sadrži vrhove četiri ugla
        dokumenta na slici. Uzima u obzir uglove vraćene iz get_corners()
        i koristi heuristiku da izabere četiri ugla koja najverovatnije predstavljaju
        uglovima dokumenta. Ako uglovi nisu pronađeni, ili četiri ugla predstavljaju
        četvorougao koji je premali ili konveksan, vraća originalna četiri ugla.
        """
        """
        def show_large(window_name, img):
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 1280, 960)
            cv2.imshow(window_name, img)
            cv2.waitKey(0)

        IM_HEIGHT, IM_WIDTH = image.shape[:2]
        image_area = IM_HEIGHT * IM_WIDTH

        # resize ako je potrebno
        max_dim = 1000
        scale = 1.0
        if max(IM_HEIGHT, IM_WIDTH) > max_dim:
            scale = max_dim / float(max(IM_HEIGHT, IM_WIDTH))
            image_proc = cv2.resize(image, (int(IM_WIDTH * scale), int(IM_HEIGHT * scale)))
        else:
            image_proc = image.copy()

        # Prikaz originalne slike
        show_large("Original", image_proc)

        gray = cv2.cvtColor(image_proc, cv2.COLOR_BGR2GRAY)
        show_large("Gray", gray)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        show_large("CLAHE (poboljšan kontrast)", gray)

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        show_large("Gaussian Blur", blurred)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)
        show_large("MORPH_CLOSE", closed)

        edged = cv2.Canny(closed, 50, 150)
        edged = cv2.dilate(edged, kernel, iterations=1)
        edged = cv2.erode(edged, kernel, iterations=1)
        show_large("Canny Edges", edged)

        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contour_display = image_proc.copy()
        cv2.drawContours(contour_display, contours, -1, (0, 255, 0), 2)
        show_large("Sve konture", contour_display)

        if not contours:
            print("⚠️ Nema pronađenih kontura, vraćam okvir slike.")
            margin_x = int(0.05 * IM_WIDTH)
            margin_y = int(0.05 * IM_HEIGHT)
            return np.array([
                [margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, IM_HEIGHT - 1 - margin_y],
                [margin_x, IM_HEIGHT - 1 - margin_y]
            ], dtype="float32")

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.03 * image_area * (scale ** 2):
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) != 4:
                continue

            pts = approx.reshape(4, 2).astype("float32")
            x, y, w, h = cv2.boundingRect(pts)
            ratio = float(w) / float(h) if h > 0 else 0

            if ratio < 0.3 or ratio > 3.0:
                continue

            if area > 0.90 * image_area * (scale ** 2):
                if not (ratio < 0.4 or ratio > 2.5):
                    continue

            cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
            if abs(cx - IM_WIDTH * scale / 2) > IM_WIDTH * scale * 0.4 or abs(
                    cy - IM_HEIGHT * scale / 2) > IM_HEIGHT * scale * 0.4:
                continue

            rect = self.order_points(pts)
            candidates.append((area, rect))

        candidate_display = image_proc.copy()
        for (_, rect) in candidates:
            cv2.polylines(candidate_display, [np.int32(rect)], True, (255, 0, 0), 2)
        show_large("Kandidati za dokument", candidate_display)

        if not candidates:
            print("⚠️ Nema validnih kandidata, vraćam okvir slike.")
            margin_x = int(0.05 * IM_WIDTH)
            margin_y = int(0.05 * IM_HEIGHT)
            return np.array([
                [margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, IM_HEIGHT - 1 - margin_y],
                [margin_x, IM_HEIGHT - 1 - margin_y]
            ], dtype="float32")

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_rect = candidates[0][1]

        inv_scale = 1.0 / scale
        best_rect[:, 0] *= inv_scale
        best_rect[:, 1] *= inv_scale

        final_display = image.copy()
        cv2.polylines(final_display, [np.int32(best_rect)], True, (0, 0, 255), 3)
        show_large("Finalni okvir dokumenta", final_display)
        cv2.destroyAllWindows()

        return best_rect



        """
        IM_HEIGHT, IM_WIDTH = image.shape[:2]
        image_area = IM_HEIGHT * IM_WIDTH

        # resize ako je potrebno
        max_dim = 1000
        scale = 1.0
        if max(IM_HEIGHT, IM_WIDTH) > max_dim:
            scale = max_dim / float(max(IM_HEIGHT, IM_WIDTH))
            image_proc = cv2.resize(image, (int(IM_WIDTH * scale), int(IM_HEIGHT * scale)))
        else:
            image_proc = image.copy()

        gray = cv2.cvtColor(image_proc, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)

        edged = cv2.Canny(closed, 50, 150)
        edged = cv2.dilate(edged, kernel, iterations=1)
        edged = cv2.erode(edged, kernel, iterations=1)

        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            # fallback: cela slika
            margin_x = int(0.05 * IM_WIDTH)
            margin_y = int(0.05 * IM_HEIGHT)
            return np.array([
                [margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, IM_HEIGHT - 1 - margin_y],
                [margin_x, IM_HEIGHT - 1 - margin_y]
            ], dtype="float32")

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.03 * image_area * (scale ** 2):  # manji minimalni prag za novčanice
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) != 4:
                continue

            pts = approx.reshape(4, 2).astype("float32")
            x, y, w, h = cv2.boundingRect(pts)
            ratio = float(w) / float(h) if h > 0 else 0

            # dopuštamo širi ratio za novčanice
            if ratio < 0.3 or ratio > 3.0:
                continue

            # ako je skoro cela slika
            if area > 0.90 * image_area * (scale ** 2):
                # za novčanice dozvoljeno, ali ako ratio nije usklađen – odbaci
                if not (ratio < 0.4 or ratio > 2.5):
                    continue

            # centar konture blizu centra slike
            cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
            if abs(cx - IM_WIDTH * scale / 2) > IM_WIDTH * scale * 0.4 or abs(
                    cy - IM_HEIGHT * scale / 2) > IM_HEIGHT * scale * 0.4:
                continue

            rect = self.order_points(pts)
            candidates.append((area, rect))

        if not candidates:
            # fallback if ništa nije pronađeno
            margin_x = int(0.05 * IM_WIDTH)
            margin_y = int(0.05 * IM_HEIGHT)
            return np.array([
                [margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, margin_y],
                [IM_WIDTH - 1 - margin_x, IM_HEIGHT - 1 - margin_y],
                [margin_x, IM_HEIGHT - 1 - margin_y]
            ], dtype="float32")

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_rect = candidates[0][1]

        inv_scale = 1.0 / scale
        best_rect[:, 0] *= inv_scale
        best_rect[:, 1] *= inv_scale

        return best_rect
        


    def load_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return

        self.is_folder_mode = True
        self.reset_interface_state()
        self.show_skip = True

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        self.image_paths = sorted([
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(exts)
        ])

        if not self.image_paths:
            messagebox.showinfo("Info", "Nema slika u folderu.")
            return

        num_images = len(self.image_paths)
        self.original_scanned_images = [None] * num_images
        self.sharpened_images = [None] * num_images
        self.scanned_images = [None] * num_images
        self.autocorrect_flags = [False] * num_images
        self.scanned_names = [None] * num_images
        self.skipped_flags = [False] * num_images
        self.current_index = 0
        self.load_current()


    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if not file_path:
            return

        self.is_folder_mode = False
        self.reset_interface_state()
        self.show_skip = False
        self.skipped_flags = [False]
        self.image_paths = [file_path]
        self.original_scanned_images = [None]
        self.sharpened_images = [None]
        self.scanned_images = [None]
        self.autocorrect_flags = [False]
        self.scanned_names = [None]

        self.current_index = 0
        self.load_current()

    #p1#
    def load_current(self):
        # Preskoči sve preskočene slike (sve dok ne nađeš nepreskočenu ili ne pređeš granicu)
        while self.current_index < len(self.image_paths) and self.skipped_flags[self.current_index]:
            self.current_index += 1

        if self.current_index >= len(self.image_paths):
            # Nema više slika za obradu

            # Pronađi poslednju nepreskočenu sliku
            last_valid_index = None
            for i in reversed(range(len(self.image_paths))):
                if not self.skipped_flags[i] and self.scanned_images[i] is not None:
                    last_valid_index = i
                    break

            if last_valid_index is not None:
                self.current_index = last_valid_index
                self.processed = self.scanned_images[self.current_index].copy()

                # Očisti canvas i labelu
                self.canvas.delete("all")
                self.label_image.config(image="")

                # Očisti dugmiće za interakciju
                for w in self.btn_frame.winfo_children():
                    w.pack_forget()

                # Rekreiraj i prikaži navigaciju i čuvanje
                self.autocheck.pack(side=tk.LEFT, padx=5)
                self.save_image_btn.pack(side=tk.LEFT, padx=5)
                self.save_pdf_btn.pack(side=tk.LEFT, padx=5)

                # Ako dugmići ne postoje (obrisani ranije), napravi ih ponovo
                if not hasattr(self, 'prev_btn') or not self.prev_btn.winfo_exists():
                    self.prev_btn = tk.Button(self.nav_frame, text="Sledeće", command=self.show_previous)
                if not hasattr(self, 'next_btn') or not self.next_btn.winfo_exists():
                    self.next_btn = tk.Button(self.nav_frame, text="Prethodno", command=self.show_next)

                self.prev_btn.pack(side=tk.LEFT, padx=5)
                self.next_btn.pack(side=tk.LEFT, padx=5)

                self.status_label.config(text="Pregled procesuiranih slika")
                self.display_processed()
                return

            else:
                # Nema ni jedne nepreskočene slike
                self.reset_interface_state()
                self.status_label.config(text="Nema izabranih stavki")
                self.canvas.delete("all")
                self.label_image.config(image="")
                return

        # Ako postoji trenutna nepreskočena slika za obradu - prikaz sa interakcijom
        path = self.image_paths[self.current_index]
        self.image = cv2.imread(path)
        self.current_filename = os.path.splitext(os.path.basename(path))[0]

        pts = self.get_contour(self.image)
        self.setup_interaction(pts)
    #p1#
    def setup_interaction(self, contour_points):
        self.canvas.delete("all");
        self.points.clear()
        img_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        max_w, max_h = 700, 500
        orig_w, orig_h = pil.size
        scale = min(max_w / orig_w, max_h / orig_h, 1.0)
        if scale < 1.0:
            pil = pil.resize((int(orig_w * scale), int(orig_h * scale)))
        self.tk_image = ImageTk.PhotoImage(pil)
        self.canvas.config(width=pil.width, height=pil.height)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        self.scale_ratio = scale

        h, w = self.image.shape[:2]
        if contour_points is not None:
            self.points = [[int(x * scale), int(y * scale)] for x, y in contour_points]
        else:
            m = 50
            self.points = [
                [m * scale, m * scale],
                [(w - m) * scale, m * scale],
                [(w - m) * scale, (h - m) * scale],
                [m * scale, (h - m) * scale]
            ]

        self.draw_points()
        self.status_label.config(text="Podesi uglove i klikni OK ili Cancel")

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        for w in self.btn_frame.winfo_children():
            w.destroy()
        tk.Button(self.btn_frame, text="OK", command=self.finalize_crop).pack(side=tk.LEFT, padx=5)
        tk.Button(self.btn_frame, text="Odustani", command=self.cancel_crop).pack(side=tk.LEFT, padx=5)
        if self.is_folder_mode:
            tk.Button(self.btn_frame, text="Preskoči", command=self.skip_image).pack(side=tk.LEFT, padx=5)
    #p#
    def draw_points(self):
        for cid in self.canvas_ids:
            self.canvas.delete(cid)
        self.canvas_ids.clear()
        if self.line_id:
            self.canvas.delete(self.line_id)

        r = 6
        for x, y in self.points:
            cid = self.canvas.create_oval(x - r, y - r, x + r, y + r, fill='yellow')
            self.canvas_ids.append(cid)

        coords = [coord for point in self.points for coord in point] + self.points[0]
        self.line_id = self.canvas.create_line(*coords, fill='red', width=2)

    def on_press(self, e):
        for i, cid in enumerate(self.canvas_ids):
            x1, y1, x2, y2 = self.canvas.coords(cid)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if abs(cx - e.x) < 10 and abs(cy - e.y) < 10:
                self.drag_idx = i
                return

    def on_drag(self, e):
        idx = getattr(self, 'drag_idx', None)
        if idx is not None:
            self.points[idx] = [e.x, e.y]
            self.draw_points()

    def on_release(self, e):
        self.drag_idx = None

    #p1#
    def finalize_crop(self):
        
        pts = np.array([[int(x / self.scale_ratio), int(y / self.scale_ratio)] for x, y in self.points],
                       dtype="float32")

        # Određivanje dimenzija buduće isečene slike
        a, b = np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])
        mw = int(max(a, b))
        a, b = np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])
        mh = int(max(a, b))

        # Perspektivna transformacija (rektifikacija)
        dst = np.array([[0, 0], [mw - 1, 0], [mw - 1, mh - 1], [0, mh - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(pts, dst)
        crop = cv2.warpPerspective(self.image, M, (mw, mh))

        # --- NOVO: IZOŠTRAVANJE U BOJI (bez gašenja boja) ---
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        sharpened_bgr = cv2.filter2D(crop, -1, kernel)

        # Čuvanje svih verzija skena
        self.cropped = crop.copy()
        self.original_scanned_images[self.current_index] = crop.copy()
        self.sharpened_images[self.current_index] = sharpened_bgr.copy()
        self.scanned_images[self.current_index] = sharpened_bgr.copy()
        self.autocorrect_flags[self.current_index] = False

        self.processed = sharpened_bgr.copy()
        self.scanned_names[self.current_index] = self.current_filename

        # Prikaz obrađene slike
        self.display_processed()

        # Navigacija i UI opcije
        if self.is_folder_mode:
            if self.current_index + 1 < len(self.image_paths):
                self.current_index += 1
                self.load_current()
            else:
                self.toggle_postscan(True)
        else:
            self.autocheck.pack(side=tk.LEFT, padx=5)
            self.save_image_btn.pack(side=tk.LEFT, padx=5)
            self.save_pdf_btn.pack(side=tk.LEFT, padx=5)

            for widget in self.btn_frame.winfo_children():
                widget.destroy()
    #p#
    def display_processed(self):
        # Resize slike pre prikaza (maksimalna dimenzija 700x500)
        rgb = cv2.cvtColor(self.processed, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        max_display_width = 700
        max_display_height = 500
        w, h = pil.size
        ratio = min(max_display_width / w, max_display_height / h, 1.0)
        if ratio < 1.0:
            pil = pil.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)

        self.tk_image = ImageTk.PhotoImage(pil)
        self.canvas.config(width=pil.width, height=pil.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        self.status_label.config(text="Skenirane slike")
    #p#
    def toggle_postscan(self, scanned_done=None):
        for w in self.btn_frame.winfo_children():
            w.destroy()

            # Ponovno kreiranje dugmića ako su obrisani ranije
        if not hasattr(self, 'prev_btn') or not self.prev_btn.winfo_exists():
            self.prev_btn = tk.Button(self.nav_frame, text="Sledeće", command=self.show_previous)
        if not hasattr(self, 'next_btn') or not self.next_btn.winfo_exists():
            self.next_btn = tk.Button(self.nav_frame, text="Prethodno", command=self.show_next)

        if not self.is_folder_mode:
            # Ne prikazuj navigacione dugmiće ako nismo u folder modu
            return

        self.autocheck.pack(side=tk.LEFT, padx=5)
        self.save_image_btn.pack(side=tk.LEFT, padx=5)
        self.save_pdf_btn.pack(side=tk.LEFT, padx=5)
        self.prev_btn.pack(side=tk.LEFT, padx=5)
        self.next_btn.pack(side=tk.LEFT, padx=5)


    def show_next(self):
        next_index = self.current_index + 1
        while next_index < len(self.scanned_images):
            if self.scanned_images[next_index] is not None:
                self.current_index = next_index
                self.processed = self.scanned_images[self.current_index].copy()
                self.display_processed()
                self.autocorrect_var.set(self.autocorrect_flags[self.current_index])
                return
            next_index += 1

        messagebox.showinfo("Info", "Nema više slika.")

    def show_previous(self):
        prev_index = self.current_index - 1
        while prev_index >= 0:
            if self.scanned_images[prev_index] is not None:
                self.current_index = prev_index
                self.processed = self.scanned_images[self.current_index].copy()
                self.display_processed()
                self.autocorrect_var.set(self.autocorrect_flags[self.current_index])
                return
            prev_index -= 1

        messagebox.showinfo("Info", "Već ste na prvoj procesuiranoj slici.")
    #p#
    def clear_nav(self):
        for w in self.nav_frame.winfo_children():
            w.pack_forget()

    def cancel_crop(self):
        self.reset_interface_state()
        self.status_label.config(text="Nema izabranih stavki")
        self.canvas.create_rectangle(0, 0, 800, 600, fill="#ccc", outline="")

    def save_as_image(self):
        if not self.scanned_images:
            messagebox.showwarning("Upozorenje", "Nema slika za čuvanje.")
            return

        folder = filedialog.askdirectory(title="Izaberite folder za čuvanje slika")
        if not folder:
            return  # korisnik je pritisnuo Cancel

        for idx, img in enumerate(self.scanned_images):
            if img is None:
                continue  # preskoči ako slika nije obrađena

            filename = self.scanned_names[idx] if idx < len(self.scanned_names) else f"slika_{idx + 1}.jpg"
            name, _ = os.path.splitext(os.path.basename(filename))
            save_path = os.path.join(folder, f"{name}.jpg")
            cv2.imwrite(save_path, img)

        messagebox.showinfo("Uspešno", "Sve slike su sačuvane.")

    def save_as_pdf(self):
        if not self.scanned_images:
            messagebox.showwarning("Upozorenje", "Nema slika za čuvanje.")
            return

        file_path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF fajl", "*.pdf")],
                                                 title="Sačuvaj kao PDF")
        if not file_path:
            return

        pil_images = []
        for img in self.scanned_images:
            if img is None:
                continue  # preskoči nepostojeće slike

            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img).convert("RGB")
            pil_images.append(pil_img)

        if pil_images:
            pil_images[0].save(file_path, save_all=True, append_images=pil_images[1:])

        messagebox.showinfo("Uspešno", "PDF je sačuvan.")
    #p1#
    def toggle_autocorrect(self):

        if not hasattr(self, "cropped") or self.original_scanned_images[self.current_index] is None:
            return

        img = self.original_scanned_images[self.current_index]

        if self.autocorrect_var.get():


            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l2 = clahe.apply(l)

            lab2 = cv2.merge((l2, a, b))
            processed = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

            # Blaga gamma korekcija (posvetljavanje papira)
            gamma = 0.9
            lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
            processed = cv2.LUT(processed, lut)

            self.scanned_images[self.current_index] = processed
            self.autocorrect_flags[self.current_index] = True

        else:
            sharpened = self.sharpened_images[self.current_index]
            if sharpened is None:
                return
            self.scanned_images[self.current_index] = sharpened.copy()
            self.autocorrect_flags[self.current_index] = False

        self.processed = self.scanned_images[self.current_index]
        self.display_processed()

    def skip_image(self):
        self.skipped_flags[self.current_index] = True
        self.original_scanned_images[self.current_index] = None
        self.sharpened_images[self.current_index] = None
        self.scanned_images[self.current_index] = None
        self.scanned_names[self.current_index] = None
        self.autocorrect_flags[self.current_index] = False

        # Pomeri se na sledeću nepreskočenu sliku
        next_index = self.current_index + 1
        while next_index < len(self.image_paths) and self.skipped_flags[next_index]:
            next_index += 1

        if next_index < len(self.image_paths):
            self.current_index = next_index
            self.load_current()
        else:
            # Nema više slika, idi na pregled poslednje obrađene (ako postoji)
            self.load_current()
    #p
    def sharpen_image(self, image):
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        return cv2.filter2D(image, -1, kernel)
    #p1#
    def reset_interface_state(self):
        # Očisti canvas i sve slike sa prikaza
        self.canvas.delete("all")

        # Resetuj liste i varijable koje drže slike i stanja
        self.image_paths = []
        self.original_scanned_images = []
        self.scanned_images = []
        self.sharpened_images = []
        self.scanned_names = []
        self.autocorrect_flags = []

        self.current_index = 0
        self.processed = None
        self.cropped = None
        self.current_filename = None

        # Resetuj UI kontrole: dugmiće, checkboxe itd.
        for widget in self.btn_frame.winfo_children():
            widget.destroy()
        for widget in self.nav_frame.winfo_children():
            widget.destroy()

        # Sakrij ili resetuj checkbox autocorrect
        self.autocorrect_var.set(False)
        self.autocheck.pack_forget()

        # Sakrij dugmad za čuvanje i navigaciju
        self.save_image_btn.pack_forget()
        self.save_pdf_btn.pack_forget()
        try:
            self.prev_btn.pack_forget()
            self.next_btn.pack_forget()
        except:
            pass


        self.points.clear()
        self.canvas_ids.clear()
        self.line_id = None
        self.drag_idx = None
# Pokretanje
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageCropApp(root)
    root.mainloop()




