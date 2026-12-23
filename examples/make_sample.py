"""Generate a small PDF with selectable text, a ruled table and a raster chart."""
from pathlib import Path
import zlib
from PIL import Image, ImageDraw


def main():
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    image = Image.new("RGB", (300, 150), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 5), "Units sold by quarter", fill="black")
    for i, height in enumerate((40, 65, 90, 110)):
        x = 20 + i * 70
        draw.rectangle((x, 130-height, x+35, 130), fill="steelblue")
        draw.text((x, 132), f"Q{i+1}", fill="black")
    pixels = zlib.compress(image.tobytes())
    content = b"""BT /F1 16 Tf 40 750 Td (Quarterly sales report) Tj
/F1 11 Tf 0 -25 Td (The North region leads annual revenue.) Tj
0 -30 Td (Revenue by region, USD thousands) Tj ET
0.6 w 40 650 m 340 650 l 340 560 l 40 560 l h S
40 620 m 340 620 l S 40 590 m 340 590 l S
200 650 m 200 560 l S
BT /F1 11 Tf 50 630 Td (Region) Tj 160 0 Td (Revenue) Tj
0 -30 Td (120) Tj -160 0 Td (North) Tj
160 -30 Td (85) Tj -160 0 Td (South) Tj ET
BT /F1 11 Tf 40 530 Td (The chart shows units sold by quarter.) Tj ET
q 300 0 0 150 40 360 cm /Im1 Do Q"""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> /XObject << /Im1 6 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width 300 /Height 150 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length " + str(len(pixels)).encode() + b" >>\nstream\n" + pixels + b"\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path = out / "sales.pdf"
    path.write_bytes(data)
    print(path)


if __name__ == "__main__":
    main()
