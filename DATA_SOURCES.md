# Nhật ký nguồn dữ liệu

> Cập nhật: 12/11/2026

## Nguyên tắc

- Thông số ưu tiên trang chính thức của hãng.
- Giá lấy từ trang bán sản phẩm cụ thể của nhà bán lẻ trong allowlist.
- Mỗi URL phải được mở và kiểm tra tại ngày ghi trong dữ liệu.
- JSON-LD chỉ hỗ trợ thu thập tên, giá và một số thuộc tính thô; không được coi
  là đủ để index nếu thiếu thông số bắt buộc.
- Mọi bản ghi phải qua `source.validate_data --strict`.

## Mẫu đã xác minh cho pipeline

### LAP026 — Apple MacBook Air 13 M4 2025

- Thông số chính hãng: https://support.apple.com/vi-vn/122209
- Giá tham khảo: https://fptshop.com.vn/may-tinh-xach-tay/macbook-air-13-m4-2025-10cpu-8gpu-16gb-256gb?sku=00917100
- Giá ghi nhận ngày 12/11/2026: 24.990.000 VND.
- Trạng thái: đạt schema 2.1 nhưng hiện `out_of_stock`, không được index.

### PHN026 — Samsung Galaxy S25 5G 12GB 256GB

- Thông số chính hãng: https://www.samsung.com/vn/business/smartphones/galaxy-s/galaxy-s25-blueblack-256gb-sm-s931bzkcxxv/
- Giá tham khảo: https://fptshop.com.vn/dien-thoai/samsung-galaxy-s25
- Giá ghi nhận ngày 12/11/2026: 17.690.000 VND.
- Trạng thái: đạt schema 2.1 và còn hàng.

### TAB001 — Samsung Galaxy Tab S10 FE WiFi 8GB 128GB

- Thông số chính hãng: https://www.samsung.com/vn/tablets/galaxy-tab-s/galaxy-tab-s10-fe-gray-128gb-sm-x520nzaaxxv/
- Nguồn hãng bổ sung về chip/sạc: https://news.samsung.com/vn/dong-galaxy-tab-s10-fe-series-mang-den-trai-nghiem-thong-minh-voi-thiet-ke-cao-cap-da-nang
- Giá tham khảo: https://fptshop.com.vn/may-tinh-bang/samsung-galaxy-tab-s10-fe
- Giá ghi nhận ngày 12/11/2026: 12.690.000 VND.
- Trạng thái: đạt schema 2.1 và còn hàng.

## Trạng thái mở rộng

- Bộ legacy: 50 sản phẩm, chưa đạt schema 2.1.
- Đã staging đúng 100 ứng viên giá: 35 laptop, 35 smartphone và 30 tablet.
- Canonical đã đạt: 24 sản phẩm; tất cả 24/24 qua strict validator.
- Tình trạng phục vụ: 19 `in_stock`, 5 `out_of_stock`. Chỉ 19 sản phẩm còn
  hàng được loader cho phép đưa vào index.
- Mục tiêu cuối: 100 sản phẩm đã xác minh, gồm 35 laptop, 35 smartphone và
  30 tablet.
- Chưa rebuild ChromaDB từ schema mới vì dữ liệu chưa đạt đủ số lượng và cổng
  chất lượng Tuần 3 chưa hoàn thành.

## Các lô mở rộng đã xác minh

### LAP027–LAP030 — Apple MacBook Pro M5 Pro/M5 Max

- Thông số chính hãng: https://www.apple.com/vn/macbook-pro/liquid-retina-xdr-display/specs/
- Giá từng cấu hình: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: từ 79.990.000 đến 130.990.000 VND.
- Trạng thái: 4/4 đạt schema 2.1 nhưng hiện đều `out_of_stock`, không được index.

### PHN027–PHN029 — Samsung Galaxy Z Flip8, A18 và Z Fold8 Ultra

- Thông số chính hãng: trang sản phẩm/model cụ thể trên `samsung.com/vn`.
- Giá từng cấu hình: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: 7.190.000, 30.990.000 và 51.990.000 VND.
- Trạng thái: 3/3 đạt schema 2.1 và còn hàng.

### TAB002–TAB005 — Samsung Galaxy Tab S12 và Tab A11 Plus

- Thông số chính hãng: trang sản phẩm/model cụ thể trên `samsung.com/vn`.
- Giá từng cấu hình: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: từ 8.590.000 đến 38.990.000 VND.
- Hai biến thể Tab A11 Plus FPT báo hết hàng không được đưa vào canonical.
- Trạng thái: 4/4 đạt schema 2.1 và còn hàng.

### PHN030–PHN031 — Xiaomi Redmi 15C và Redmi A7

- Thông số chính hãng: trang thông số model cụ thể trên `mi.com`.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: 4.490.000 và 3.690.000 VND.
- Trạng thái: 2/2 đạt schema 2.1 và còn hàng.

### TAB006–TAB008 — Huawei MatePad và Lenovo Legion Tab

- Thông số chính hãng: Huawei Việt Nam/Hong Kong và Lenovo PSREF.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: từ 9.690.000 đến 15.490.000 VND.
- Trạng thái: 3/3 đạt schema 2.1 và còn hàng.
- Một ứng viên Redmi Pad 2 WiFi 4GB 256GB không được nhập vì tổ hợp RAM/bộ nhớ
  trên trang bán lẻ không xuất hiện trong danh sách cấu hình chính hãng.

### LAP031–LAP035 — Laptop văn phòng và gaming đang còn hàng

- Model: ASUS ExpertBook P1, ASUS Vivobook 16, Dell Pro 15 Essential, Lenovo
  IdeaPad Slim 3 và ASUS TUF Gaming A14.
- Thông số chính hãng: ASUS Tech Specs, Dell Owner's Manual và Lenovo PSREF;
  URL model cụ thể được lưu trong CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, kiểm tra ngày 12/11/2026.
- Giá ghi nhận: từ 15.490.000 đến 48.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng.
- Pin được lưu theo Wh nếu hãng không công bố runtime. Chỉ Lenovo 50Wh có thêm
  mốc tối đa 12 giờ phát video theo điều kiện thử nghiệm của hãng.
