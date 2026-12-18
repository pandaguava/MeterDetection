package com.example.meterdetection

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.*
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.widget.ImageButton
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.graphics.createBitmap
import androidx.core.graphics.withTranslation
import java.util.Locale
import java.util.concurrent.ExecutorService
import kotlin.math.min
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private val Edge_Model_Name: String = "best.onnx"
    private val Edge_Model_Json: String = "notes.json"

    private lateinit var edgeDetector: Predictor
    private var imageCapture: ImageCapture? = null
    private var camera: androidx.camera.core.Camera? = null
    private var isFlashOn = false
    private lateinit var cameraExecutor: ExecutorService

    private var lastAnalysisTime = 0L
    private val analysisInterval = 1000L
    @Volatile private var currentZoomRatio = 3.0f

    // 自動存檔節流：同一讀數不重複存、兩次存檔至少間隔 5 秒
    private var lastAutoSaveTime = 0L
    private var lastAutoSaveReading: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val prefs = getSharedPreferences("MeterSettings", MODE_PRIVATE)
        currentZoomRatio = prefs.getFloat("zoom_ratio", 3.0f)

        edgeDetector = Predictor(this, Edge_Model_Name, Edge_Model_Json)
        edgeDetector.setConfidenceThreshold(prefs.getFloat("conf_threshold", 0.40f))

        cameraExecutor = Executors.newSingleThreadExecutor()

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE)
        }

        findViewById<ImageButton>(R.id.btnCapture).setOnClickListener { takePhoto() }
        findViewById<ImageButton>(R.id.btnFlash).setOnClickListener { toggleFlash() }
        findViewById<ImageButton>(R.id.btnSettings).setOnClickListener { showSettingsDialog() }

        // 第一次開啟時自動顯示使用說明；之後可從設定 →「關於」再打開
        if (!prefs.getBoolean("about_shown", false)) {
            showAboutDialog()
            prefs.edit { putBoolean("about_shown", true) }
        }
    }

    // 原本缺這段：第一次安裝授權後不會啟動相機
    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE) {
            if (allPermissionsGranted()) startCamera()
            else Toast.makeText(this, "需要相機權限", Toast.LENGTH_LONG).show()
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            // 三個 use case 統一 4:3，OverlayView 的座標對應才會準
            val ratio43 = AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY

            val imageAnalyzer = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(ratio43)
                        // 預設 640x480 太小，錶盤上的數字刻度會糊掉
                        .setResolutionStrategy(ResolutionStrategy(Size(1280, 960),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                        .build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { imageProxy ->
                        try {
                            val now = System.currentTimeMillis()
                            if (now - lastAnalysisTime >= analysisInterval) {
                                lastAnalysisTime = now
                                val bitmap = imageProxyToBitmap(imageProxy)
                                if (bitmap != null) {
                                    val results = edgeDetector.detect(bitmap)
                                    maybeAutoSave(bitmap, results, now)
                                    runOnUiThread {
                                        findViewById<OverlayView>(R.id.overlayView)
                                            .setPredictResults(results, currentZoomRatio)
                                    }
                                }
                            }
                        } catch (e: Exception) {
                            Log.e(TAG, "分析失敗", e)
                        } finally {
                            imageProxy.close()
                        }
                    }
                }

            val preview = Preview.Builder()
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio43).build())
                .build().also {
                    it.setSurfaceProvider(findViewById<PreviewView>(R.id.viewFinder).surfaceProvider)
                }

            imageCapture = ImageCapture.Builder()
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio43).build())
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalyzer
                )
                setupZoomControl()
            } catch (e: Exception) {
                Log.e(TAG, "啟動失敗", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun maybeAutoSave(bitmap: Bitmap, results: List<Predictor.Result>, now: Long) {
        // 多電表：畫面中每一台都讀到、且 panel 信心 > 0.7 才存；同一組讀數不重複存
        val meters = Predictor.metersOf(results)
        if (meters.isEmpty()) return
        if (meters.any { it.fullReading == null || it.score <= 0.70f }) return
        val reading = meters.joinToString("-") { it.fullReading!! }
        if (reading == lastAutoSaveReading || now - lastAutoSaveTime < 5000L) return
        lastAutoSaveReading = reading
        lastAutoSaveTime = now
        saveResultToGallery(bitmap, results)
    }

    private fun takePhoto() {
        val imageCapture = imageCapture ?: return
        // 推論很重，callback 放在背景執行緒，不要卡 UI
        imageCapture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                // 兩階段要從高解析度原圖裁切，所以拍照時不縮圖（jpegSampleSize = 1）
                val bitmap = try { imageProxyToBitmap(image, jpegSampleSize = 1) } finally { image.close() }
                if (bitmap == null) {
                    runOnUiThread { Toast.makeText(baseContext, "影像轉換失敗", Toast.LENGTH_SHORT).show() }
                    return
                }
                val results = edgeDetector.detectTwoStage(bitmap)
                val meters = Predictor.metersOf(results)
                val message = when {
                    meters.isEmpty() -> "無目標（偵測到 ${results.size} 個物件）\n${edgeDetector.lastDebug}\n${bitmap.width}x${bitmap.height}"
                    meters.size == 1 -> meters[0].fullReading?.let { "讀數: $it" } ?: meters[0].status
                    else -> meters.joinToString("\n") { "#${it.meterNo}  ${it.fullReading ?: it.status}" }
                }
                runOnUiThread { Toast.makeText(baseContext, message, Toast.LENGTH_LONG).show() }
                saveResultToGallery(bitmap, results)
            }

            override fun onError(exception: ImageCaptureException) {
                Log.e(TAG, "拍照失敗: ${exception.message}", exception)
            }
        })
    }

    /** 轉成「已轉正」的 Bitmap（直拍就是直的） */
    private fun imageProxyToBitmap(image: ImageProxy, jpegSampleSize: Int = 2): Bitmap? {
        return try {
            val rotation = image.imageInfo.rotationDegrees
            val raw: Bitmap = if (image.format == ImageFormat.JPEG) {
                val buffer = image.planes[0].buffer
                val bytes = ByteArray(buffer.remaining())
                buffer.get(bytes)
                // 預設縮一半（仍遠大於模型的 960）；拍照兩階段傳 1 用全解析度
                val opts = BitmapFactory.Options().apply { inSampleSize = jpegSampleSize }
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts) ?: return null
            } else {
                // RGBA_8888：ARGB_8888 Bitmap 的記憶體排列就是 RGBA，可直接整塊複製
                val plane = image.planes[0]
                val strideW = plane.rowStride / plane.pixelStride
                val buffer = plane.buffer.apply { rewind() }
                val tmp = createBitmap(strideW, image.height)   // 預設 ARGB_8888
                tmp.copyPixelsFromBuffer(buffer)
                if (strideW == image.width) tmp
                else Bitmap.createBitmap(tmp, 0, 0, image.width, image.height)
            }
            // 原本 JPEG 分支直接 return，沒有轉正 → 直拍變橫的
            if (rotation == 0) raw
            else {
                val m = Matrix().apply { postRotate(rotation.toFloat()) }
                val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
                if (rotated !== raw) raw.recycle()   // 全解析度一張約 48MB，轉完立刻釋放
                rotated
            }
        } catch (e: Exception) {
            Log.e(TAG, "imageProxyToBitmap 失敗", e)
            null
        }
    }

    private fun saveResultToGallery(bitmap: Bitmap, results: List<Predictor.Result>) {
        val resultBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(resultBitmap)

        val meters = Predictor.metersOf(results)
        val multi = meters.size > 1
        fun isDialLabel(l: String) = l.contains("clock") || l.contains("back")
        // 每台電表的錶盤大小（字級、線寬跟著錶盤走，電表在畫面中很小時才不會擠成一團）
        fun dialSizeOf(no: Int): Float {
            val ds = results.filter { it.meterNo == no && isDialLabel(it.label) }.map { min(it.width, it.height) }.sorted()
            return if (ds.isNotEmpty()) ds[ds.size / 2] else maxOf(resultBitmap.width, resultBitmap.height) / 10f
        }
        val allDs = meters.map { dialSizeOf(it.meterNo) }.sorted()
        val medianDs = if (allDs.isNotEmpty()) allDs[allDs.size / 2] else maxOf(resultBitmap.width, resultBitmap.height) / 10f

        val boxPaint = Paint().apply {
            style = Paint.Style.STROKE
            strokeWidth = maxOf(2f, medianDs / 45f)
            isAntiAlias = true
        }
        val textPaint = Paint().apply {
            color = Color.BLACK
            typeface = Typeface.DEFAULT_BOLD
            isAntiAlias = true
        }
        val bgPaint = Paint().apply {
            color = Color.WHITE
            style = Paint.Style.FILL
            isAntiAlias = true
        }

        /** 畫白底黑字標籤（水平置中於 cx、上緣在 top），回傳標籤下緣 y */
        fun drawTag(text: String, cx: Float, top: Float, size: Float): Float {
            textPaint.textSize = size
            val tw = textPaint.measureText(text)
            val fm = textPaint.fontMetrics
            val th = fm.descent - fm.ascent
            val pad = size * 0.2f
            val rect = RectF(cx - tw / 2 - pad, top, cx + tw / 2 + pad, top + th + pad * 2)
            canvas.drawRoundRect(rect, pad, pad, bgPaint)
            canvas.drawText(text, cx - tw / 2, rect.bottom - pad - fm.descent, textPaint)
            return rect.bottom
        }

        // 框線：panel 只畫有參與讀數的（meterNo > 0）
        results.forEach { res ->
            val label = res.label.lowercase()
            boxPaint.color = when {
                label.contains("panel") -> if (res.meterNo > 0) Color.YELLOW else Color.TRANSPARENT
                isDialLabel(label) -> Color.GREEN
                label.contains("pointer") -> Color.BLUE
                else -> Color.TRANSPARENT
            }
            if (boxPaint.color != Color.TRANSPARENT) {
                canvas.withTranslation(res.x, res.y) {
                    rotate(Math.toDegrees(res.angle.toDouble()).toFloat())
                    drawRect(RectF(-res.width / 2, -res.height / 2, res.width / 2, res.height / 2), boxPaint)
                }
            }
        }

        // 每台電表：錶盤下方畫該位數字，整台電表下方畫 5 位讀數（多台加 #編號）
        for (m in meters) {
            val ds = dialSizeOf(m.meterNo)
            var bottom = m.y + m.height / 2
            results.filter { it.meterNo == m.meterNo && isDialLabel(it.label) && it.reading != null }.forEach { d ->
                bottom = maxOf(bottom, drawTag(d.reading.toString(), d.x, d.y + d.height / 2 + ds * 0.08f, ds * 0.45f))
            }
            val body = m.fullReading ?: m.status
            val text = if (multi) "#${m.meterNo}  $body" else body
            drawTag(text, m.x, bottom + ds * 0.12f, ds * (if (m.fullReading != null) 0.6f else 0.3f))
        }

        val filename = "meter_${System.currentTimeMillis()}.jpg"
        val contentValues = android.content.ContentValues().apply {
            put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, filename)
            put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(android.provider.MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MeterDetection")
        }
        contentResolver.insert(android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)?.let { uri ->
            contentResolver.openOutputStream(uri)?.use { resultBitmap.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        }
        resultBitmap.recycle()
    }

    private fun showSettingsDialog() {
        val builder = android.app.AlertDialog.Builder(this)
        builder.setTitle("辨識門檻")
        val layout = android.widget.LinearLayout(this)
        layout.orientation = android.widget.LinearLayout.VERTICAL
        layout.setPadding(60, 40, 60, 40)
        val statusText = TextView(this)
        statusText.text = getString(R.string.threshold_label, edgeDetector.getConfidenceThreshold())
        layout.addView(statusText)
        val seekBar = SeekBar(this)
        seekBar.max = 70
        seekBar.progress = Math.round((edgeDetector.getConfidenceThreshold() - 0.2f) * 100)
        seekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar?, progress: Int, fromUser: Boolean) {
                statusText.text = getString(R.string.threshold_label, 0.2f + progress / 100.0f)
            }
            override fun onStartTrackingTouch(s: SeekBar?) {}
            override fun onStopTrackingTouch(s: SeekBar?) {}
        })
        layout.addView(seekBar)
        builder.setView(layout)
        builder.setPositiveButton("確定") { _, _ ->
            val finalVal = 0.2f + (seekBar.progress / 100.0f)
            edgeDetector.setConfidenceThreshold(finalVal)
            getSharedPreferences("MeterSettings", MODE_PRIVATE).edit { putFloat("conf_threshold", finalVal) }
        }
        builder.setNeutralButton("關於") { _, _ -> showAboutDialog() }
        builder.show()
    }

    /** 關於／使用說明：版本、操作方式、限制、授權與原始碼連結 */
    private fun showAboutDialog() {
        val version = try {
            packageManager.getPackageInfo(packageName, 0).versionName ?: ""
        } catch (_: Exception) { "" }

        val text = """
            |MeterDetection  v$version
            |離線讀取五圓盤指針式電表
            |
            |【使用方式】
            |• 將電表的 5 個錶盤完整放進畫面，盡量正對拍攝
            |• 即時預覽每秒辨識一次，讀數顯示在電表下方
            |• 按快門以全解析度辨識，結果存到相簿 Pictures/MeterDetection
            |• 一張圖可同時辨識多個電表，依由上而下、由左而右標上 #1、#2…
            |• 光線不足可開閃光燈；電表太小時可用縮放拉近
            |• 一直讀不到時，可在設定調低「辨識門檻」
            |
            |【注意】
            |• 個位指針剛好壓在刻度線上時，讀數可能差 1
            |• 白色或淺色指針的電表辨識率較低
            |• 辨識結果僅供參考，請自行核對
            |• 所有辨識都在手機上完成，照片不會上傳
            |
            |【授權】
            |本程式為自由軟體，以 GNU AGPL-3.0 授權發布。
            |原始碼：https://github.com/pandaguava/MeterDetection
            |
            |模型以 Ultralytics YOLO 訓練（AGPL-3.0）
            |ONNX Runtime（MIT）
            |AndroidX CameraX（Apache-2.0）
            |
            |Copyright (C) 2026 pandaguava
        """.trimMargin()

        val pad = (20 * resources.displayMetrics.density).toInt()
        val tv = TextView(this).apply {
            setText(text)
            setTextIsSelectable(true)
            textSize = 14f
            setLineSpacing(0f, 1.15f)
            setPadding(pad, pad / 2, pad, pad / 2)
        }
        android.text.util.Linkify.addLinks(tv, android.text.util.Linkify.WEB_URLS)   // 原始碼網址可點
        val scroll = android.widget.ScrollView(this).apply { addView(tv) }

        android.app.AlertDialog.Builder(this)
            .setTitle("關於與使用說明")
            .setView(scroll)
            .setPositiveButton("確定", null)
            .show()
    }

    private fun toggleFlash() {
        isFlashOn = !isFlashOn
        camera?.cameraControl?.enableTorch(isFlashOn)
        findViewById<ImageButton>(R.id.btnFlash).setColorFilter(if (isFlashOn) Color.YELLOW else Color.WHITE)
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    private fun setupZoomControl() {
        val zoomBar = findViewById<SeekBar>(R.id.zoomBar)
        val txtZoom = findViewById<TextView>(R.id.txtZoom)
        zoomBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                applyZoom(0.5f + progress / 10.0f)
                txtZoom.text = String.format(Locale.US, "%.1fx", currentZoomRatio)
                getSharedPreferences("MeterSettings", MODE_PRIVATE).edit { putFloat("zoom_ratio", currentZoomRatio) }
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
        // 先掛 listener 再設定進度，且直接套用一次（進度值沒變時 listener 不會觸發）
        applyZoom(currentZoomRatio)
        updateZoomUI(currentZoomRatio)
    }

    /** 夾在鏡頭支援範圍內，超出範圍 setZoomRatio 會失敗 */
    private fun applyZoom(ratio: Float) {
        val zs = camera?.cameraInfo?.zoomState?.value
        val clamped = if (zs != null) ratio.coerceIn(zs.minZoomRatio, zs.maxZoomRatio) else ratio
        camera?.cameraControl?.setZoomRatio(clamped)
        currentZoomRatio = clamped
    }

    private fun updateZoomUI(ratio: Float) {
        findViewById<SeekBar>(R.id.zoomBar).progress = Math.round((ratio - 0.5f) * 10)
        findViewById<TextView>(R.id.txtZoom).text = String.format(Locale.US, "%.1fx", ratio)
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        try { cameraExecutor.awaitTermination(2, java.util.concurrent.TimeUnit.SECONDS) } catch (_: Exception) {}
        edgeDetector.close()
    }

    companion object {
        private const val TAG = "MeterDetection"
        private const val REQUEST_CODE = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }
}
