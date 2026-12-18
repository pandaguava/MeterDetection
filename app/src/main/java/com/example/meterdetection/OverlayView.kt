package com.example.meterdetection

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private var results: List<Predictor.Result> = emptyList()

    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.BLACK
        textSize = 80f
        typeface = Typeface.DEFAULT_BOLD
        isAntiAlias = true
    }

    private val bgPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    fun setPredictResults(newResults: List<Predictor.Result>, zoom: Float) {
        this.results = newResults
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (results.isEmpty()) return

        val viewW = width.toFloat()
        val viewH = height.toFloat()
        val meters = Predictor.metersOf(results)
        val multi = meters.size > 1

        // 影像座標 → View 座標（PreviewView 預設 FILL_CENTER；前提：Preview 與 ImageAnalysis 同為 4:3）
        fun mapRect(r: Predictor.Result): RectF {
            val srcW = r.srcWidth.toFloat(); val srcH = r.srcHeight.toFloat()
            val s = max(viewW / srcW, viewH / srcH)
            val ox = (viewW - srcW * s) / 2f; val oy = (viewH - srcH * s) / 2f
            return RectF(r.x * s + ox, r.y * s + oy, r.width * s, r.height * s)  // (中心x, 中心y, 寬, 高)
        }
        fun isDialLabel(l: String) = l.contains("clock") || l.contains("back")

        // 1) 框線：panel 只畫有參與讀數的（meterNo > 0）
        results.forEach { result ->
            val label = result.label.lowercase()
            boxPaint.color = when {
                label.contains("panel") -> if (result.meterNo > 0) Color.YELLOW else Color.TRANSPARENT
                isDialLabel(label) -> Color.GREEN
                label.contains("pointer") -> Color.BLUE
                else -> Color.TRANSPARENT
            }
            if (boxPaint.color != Color.TRANSPARENT) {
                val v = mapRect(result)
                canvas.save()
                canvas.translate(v.left, v.top)
                canvas.rotate(Math.toDegrees(result.angle.toDouble()).toFloat())
                canvas.drawRect(RectF(-v.right / 2, -v.bottom / 2, v.right / 2, v.bottom / 2), boxPaint)
                canvas.restore()
            }
        }

        // 2) 每台電表：錶盤下方畫該位數字，整台電表下方畫 5 位讀數（多台加 #編號）
        for (m in meters) {
            val dials = results.filter { it.meterNo == m.meterNo && isDialLabel(it.label) }
            val ds = dials.map { val v = mapRect(it); min(v.right, v.bottom) }.sorted()
                .let { if (it.isNotEmpty()) it[it.size / 2] else 120f }
            val digitSize = (ds * 0.45f).coerceIn(28f, 90f)
            val pv = mapRect(m)
            var bottom = pv.top + pv.bottom / 2
            dials.filter { it.reading != null }.forEach { d ->
                val v = mapRect(d)
                bottom = maxOf(bottom, drawLabel(canvas, d.reading.toString(), v.left,
                    v.top + v.bottom / 2 + digitSize * 0.7f, digitSize))
            }
            val body = m.fullReading ?: m.status
            if (body.isEmpty()) continue
            val text = if (multi) "#${m.meterNo}  $body" else body
            val size = if (m.fullReading != null) (ds * 0.6f).coerceIn(32f, 100f) else (ds * 0.3f).coerceIn(28f, 60f)
            drawLabel(canvas, text, pv.left, bottom + size * 0.9f, size)
        }
    }

    /** 以 (x, y) 為中心畫白底黑字標籤，回傳標籤下緣 y */
    private fun drawLabel(canvas: Canvas, text: String, x: Float, y: Float, size: Float): Float {
        textPaint.textSize = size
        val textWidth = textPaint.measureText(text)
        val fontMetrics = textPaint.fontMetrics
        val textHeight = fontMetrics.descent - fontMetrics.ascent
        val padding = 15f
        val rect = RectF(
            x - textWidth / 2 - padding,
            y - textHeight / 2 - padding,
            x + textWidth / 2 + padding,
            y + textHeight / 2 + padding
        )
        canvas.drawRoundRect(rect, 15f, 15f, bgPaint)
        canvas.drawText(text, x - textWidth / 2, y + textHeight / 2 - fontMetrics.descent, textPaint)
        return rect.bottom
    }
}
