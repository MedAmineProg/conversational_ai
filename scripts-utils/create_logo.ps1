Add-Type -AssemblyName System.Drawing

# Create TEKUP logo
$bitmap = New-Object System.Drawing.Bitmap(200, 100)
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$graphics.Clear([System.Drawing.Color]::FromArgb(0, 51, 102))
$font = New-Object System.Drawing.Font('Arial', 16, [System.Drawing.FontStyle]::Bold)
$font2 = New-Object System.Drawing.Font('Arial', 10)
$brush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::White)
$graphics.DrawString('TEKUP', $font, $brush, 60, 30)
$graphics.DrawString('University', $font2, $brush, 70, 55)
$bitmap.Save('img\tekup.png', [System.Drawing.Imaging.ImageFormat]::Png)
$graphics.Dispose()
$bitmap.Dispose()
$font.Dispose()
$font2.Dispose()
$brush.Dispose()

# Create company logo placeholder
$bitmap2 = New-Object System.Drawing.Bitmap(200, 100)
$graphics2 = [System.Drawing.Graphics]::FromImage($bitmap2)
$graphics2.Clear([System.Drawing.Color]::FromArgb(102, 102, 102))
$font3 = New-Object System.Drawing.Font('Arial', 14, [System.Drawing.FontStyle]::Bold)
$brush2 = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::White)
$graphics2.DrawString('COMPANY', $font3, $brush2, 50, 35)
$graphics2.DrawString('LOGO', $font3, $brush2, 70, 55)
$bitmap2.Save('img\logoSociete.png', [System.Drawing.Imaging.ImageFormat]::Png)
$graphics2.Dispose()
$bitmap2.Dispose()
$font3.Dispose()
$brush2.Dispose()

Write-Host "Logos created successfully:"
Write-Host "- img\tekup.png"
Write-Host "- img\logoSociete.png"