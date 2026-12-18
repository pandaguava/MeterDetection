package com.example.meterdetection

import android.content.Context
import android.graphics.*
import android.util.Log
import ai.onnxruntime.*
import java.nio.FloatBuffer
import org.json.JSONObject
import kotlin.math.*

class Predictor(context: Context, modelName: String, jsonName: String) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    @Volatile private var confidenceThreshold: Float = 0.25f
    private val labelMap = mutableMapOf<Int, String>()

    // 重複使用的緩衝區（避免每秒配置 11MB）
    private val imgSize = 960
    private val letterboxBitmap = Bitmap.createBitmap(imgSize, imgSize, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val pixels = IntArray(imgSize * imgSize)
    private val floatBuffer = FloatBuffer.allocate(3 * imgSize * imgSize)
    private val drawPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var loggedShape = false
    @Volatile var lastDebug: String = ""
        private set
    private var lastInferDebug: String = ""

    fun setConfidenceThreshold(cf: Float) { confidenceThreshold = cf }
    fun getConfidenceThreshold(): Float = confidenceThreshold

    data class Result(
        val x: Float, val y: Float,            // 原始影像像素中心座標
        val width: Float, val height: Float,   // 原始影像像素寬高
        val label: String, val score: Float,
        val angle: Float,                      // 旋轉弧度
        val srcWidth: Int, val srcHeight: Int,
        var reading: Int? = null,
        var fullReading: String? = null,
        var status: String = "無目標",
        var meterNo: Int = 0                    // 第幾台電表（閱讀順序 1,2,3…；0 = 不屬於任何電表）
    )

    init {
        val modelBytes = context.assets.open(modelName).readBytes()
        session = env.createSession(modelBytes)
        inputName = session.inputNames.iterator().next()
        // 類別名稱以 ONNX 內建的 Ultralytics metadata 為準（訓練時真正用的 id↔名稱）
        // 格式像 "{0: 'panel', 1: 'pointer', ...}"；讀不到才退回 notes.json
        val metaNames = try { session.metadata.customMetadata["names"] } catch (e: Exception) { null }
        if (metaNames != null) {
            Regex("""(\d+)\s*:\s*['"]([^'"]*)['"]""").findAll(metaNames).forEach {
                labelMap[it.groupValues[1].toInt()] = it.groupValues[2].lowercase().trim()
            }
            Log.i(TAG, "labels 來源 = ONNX metadata")
        }
        if (labelMap.isEmpty()) {
            val jsonString = context.assets.open(jsonName).bufferedReader().use { it.readText() }
            val categories = JSONObject(jsonString).getJSONArray("categories")
            for (i in 0 until categories.length()) {
                val item = categories.getJSONObject(i)
                labelMap[item.getInt("id")] = item.getString("name").lowercase().trim()
            }
            Log.w(TAG, "labels 來源 = $jsonName（可能與模型不一致）")
        }
        Log.i(TAG, "input=$inputName ${session.inputInfo[inputName]?.info}")
        session.outputInfo.forEach { (k, v) -> Log.i(TAG, "output=$k ${v.info}") }
        Log.i(TAG, "labels=$labelMap")
    }

    /**
     * 單階段：整張圖推論一次 + 讀數（即時預覽用）
     * 分析執行緒與拍照執行緒都會呼叫，共用緩衝區所以要同步
     */
    @Synchronized
    fun detect(bitmap: Bitmap): List<Result> {
        val all = infer(bitmap)
        val synthetic = processMeterReadingLogic(all)
        // 畫面/存檔只顯示過門檻的物件（含被「補指針」選用的低分指針）
        val shown = all.filter { it.score > thresholdOf(it) || it.meterNo > 0 }.toMutableList()
        shown.addAll(synthetic)
        lastDebug = "$lastInferDebug 顯示=${shown.size} 候選=${all.size}"
        Log.d(TAG, "detect ${bitmap.width}x${bitmap.height}: $lastDebug " +
            shown.groupingBy { it.label }.eachCount())
        return shown
    }

    /**
     * 兩階段（拍照用，請傳入高解析度原圖）：與 meter_read.py 的 detect_two_stage 相同
     *  1. 整張圖先跑一次，找出每台電表
     *  2. 電表在模型輸入中太小（錶盤 < STAGE2_DIAL_PX）時，把那台電表連同周圍裁切出來再跑一次，
     *     讓它用滿 960 解析度；座標換回原圖後重新讀數
     *  第二階段讀不出來、而第一階段有讀數時，保留第一階段的結果
     * 回傳的清單只含各台電表自己的物件（panel、5 個錶盤、用到的指針），畫圖不會重複
     */
    @Synchronized
    fun detectTwoStage(bitmap: Bitmap): List<Result> {
        val stage1 = detect(bitmap)
        val meters1 = metersOf(stage1)
        if (meters1.isEmpty()) return stage1

        val inputScale = imgSize.toFloat() / max(bitmap.width, bitmap.height)
        val final = mutableListOf<Result>()
        var cropped = 0
        for (m in meters1) {
            val stage1Objs = stage1.filter { it.meterNo == m.meterNo }   // panel、5 個錶盤、用到的指針
            val ds = stage1Objs.filter { isDial(it) }.map { min(it.width, it.height) }.sorted()
                .let { if (it.isNotEmpty()) it[it.size / 2] else min(m.width, m.height) }
            if (ds * inputScale >= STAGE2_DIAL_PX) {          // 已經夠大，不必重跑
                final.addAll(stage1Objs); continue
            }

            // 裁切範圍：panel 外接矩形，四周再留 CROP_MARGIN 個錶盤大小（刻度數字常超出 panel）
            val c = abs(cos(m.angle)); val sn = abs(sin(m.angle))
            val hw = (m.width * c + m.height * sn) / 2 + ds * CROP_MARGIN
            val hh = (m.width * sn + m.height * c) / 2 + ds * CROP_MARGIN
            val l = max(0f, m.x - hw).toInt()
            val t = max(0f, m.y - hh).toInt()
            val r = min(bitmap.width.toFloat(), m.x + hw).toInt()
            val b = min(bitmap.height.toFloat(), m.y + hh).toInt()
            if (r - l < 8 || b - t < 8) { final.addAll(stage1Objs); continue }

            val crop = Bitmap.createBitmap(bitmap, l, t, r - l, b - t)
            val cropAll = infer(crop).map {
                it.copy(x = it.x + l, y = it.y + t, srcWidth = bitmap.width, srcHeight = bitmap.height)
            }
            if (crop !== bitmap) crop.recycle()

            val syn = processMeterReadingLogic(cropAll)
            val cropObjs = cropAll + syn
            // 裁切圖裡可能也看到鄰近電表的一角：取 panel 中心最接近第一階段那台的
            val best = metersOf(cropObjs).minByOrNull { hypot(it.x - m.x, it.y - m.y) }
            if (best == null || (best.fullReading == null && m.fullReading != null)) {
                final.addAll(stage1Objs); continue
            }
            cropped++
            val bestNo = best.meterNo
            val objs = cropObjs.filter { it.meterNo == bestNo }
            objs.forEach { it.meterNo = m.meterNo }               // 沿用第一階段的閱讀順序編號
            final.addAll(objs)
        }
        lastDebug = "$lastDebug 二階段裁切=$cropped/${meters1.size}"
        Log.d(TAG, "detectTwoStage: $lastDebug")
        return final
    }

    /** 推論一次：回傳分數 > MIN_CONF 的全部候選（座標為傳入 bitmap 的像素座標） */
    private fun infer(bitmap: Bitmap): List<Result> {
        val size = imgSize.toFloat()
        // Ultralytics letterbox 用灰色 114 填邊
        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        val scale = size / max(bitmap.width, bitmap.height).toFloat()
        val scaledW = bitmap.width * scale
        val scaledH = bitmap.height * scale
        val padX = (size - scaledW) / 2f
        val padY = (size - scaledH) / 2f
        letterboxCanvas.drawBitmap(
            bitmap,
            Rect(0, 0, bitmap.width, bitmap.height),
            RectF(padX, padY, padX + scaledW, padY + scaledH),
            drawPaint
        )

        letterboxBitmap.getPixels(pixels, 0, imgSize, 0, 0, imgSize, imgSize)
        floatBuffer.clear()
        val plane = imgSize * imgSize
        for (i in 0 until plane) {
            val p = pixels[i]
            floatBuffer.put(i, ((p shr 16) and 0xFF) / 255f)
            floatBuffer.put(plane + i, ((p shr 8) and 0xFF) / 255f)
            floatBuffer.put(2 * plane + i, (p and 0xFF) / 255f)
        }
        floatBuffer.rewind()

        // 先在 960 座標系收集 [x,y,w,h,score,cls,angle]
        val dets = mutableListOf<FloatArray>()
        var fmt: String
        var maxScore = 0f
        var unknownCls = 0
        // OnnxTensor / OrtSession.Result 都是 native 記憶體，必須 close，否則每秒漏一次
        OnnxTensor.createTensor(env, floatBuffer, longArrayOf(1, 3, imgSize.toLong(), imgSize.toLong())).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { output ->
                @Suppress("UNCHECKED_CAST")
                val out = (output[0].value as Array<Array<FloatArray>>)[0]
                val d1 = out.size
                val d2 = out.firstOrNull()?.size ?: 0
                fmt = "[1,$d1,$d2]"
                if (!loggedShape) { loggedShape = true; Log.i(TAG, "output shape = $fmt") }

                if (d2 == 7) {
                    // A. YOLO26 end2end：[1, 300, 7] = x, y, w, h, score, cls, angle（已做完 NMS）
                    fmt += " e2e"
                    for (row in out) {
                        maxScore = max(maxScore, row[4])
                        if (row[4] > MIN_CONF) dets.add(row.copyOf())
                    }
                } else if (d1 in 6 until d2) {
                    // B. 原始輸出：[1, 4+nc+1, N]，每欄 = x, y, w, h, cls0..clsN-1, angle，需自己做 NMS
                    val nc = d1 - 5
                    fmt += " raw nc=$nc"
                    for (j in 0 until d2) {
                        var best = 0f; var bestC = 0
                        for (c in 0 until nc) {
                            val s = out[4 + c][j]
                            if (s > best) { best = s; bestC = c }
                        }
                        maxScore = max(maxScore, best)
                        if (best > MIN_CONF) {
                            dets.add(floatArrayOf(out[0][j], out[1][j], out[2][j], out[3][j],
                                best, bestC.toFloat(), out[d1 - 1][j]))
                        }
                    }
                    val kept = nms(dets, 0.7f)
                    dets.clear(); dets.addAll(kept)
                } else {
                    fmt += " 未知格式"
                    Log.e(TAG, "無法解析的輸出格式 $fmt")
                }
            }
        }

        val all = mutableListOf<Result>()
        for (row in dets) {
            val label = labelMap[row[5].toInt()]
            if (label == null) { unknownCls++; continue }
            all.add(Result(
                x = (row[0] - padX) / scale, y = (row[1] - padY) / scale,
                width = row[2] / scale, height = row[3] / scale,
                label = label, score = row[4], angle = row[6],
                srcWidth = bitmap.width, srcHeight = bitmap.height
            ))
        }
        lastInferDebug = "out=$fmt 最高分=%.2f 門檻=%.2f 類別對不上=%d"
            .format(maxScore, confidenceThreshold, unknownCls)
        return all
    }

    private fun isDial(r: Result) = r.label.contains("clock") || r.label.contains("back")
    private fun isPointer(r: Result) = r.label.contains("pointer")
    private fun thresholdOf(r: Result): Float = when {
        isPointer(r) -> min(PTR_CONF, confidenceThreshold)
        isDial(r) -> min(DIAL_CONF, confidenceThreshold)
        else -> confidenceThreshold
    }

    /**
     * 多電表讀數主流程（與 meter_read.py 的 read_meters 相同）
     * 每個 panel 各讀一次；讀數寫在 panel 的 fullReading/status，panel 與其 5 個錶盤、用到的指針都標上 meterNo
     * @param all 分數 > MIN_CONF 的全部候選
     * @return 為「沒抓到 panel 的電表」合成的 panel（需加入顯示清單）
     */
    private fun processMeterReadingLogic(all: List<Result>): List<Result> {
        val objs = all.filter { it.score > thresholdOf(it) }
        val dials = objs.filter { isDial(it) }

        // 1) panel：去掉被另一個更高分 panel 互相包住的重複框
        val panels = mutableListOf<Result>()
        for (p in objs.filter { it.label.contains("panel") }.sortedByDescending { it.score }) {
            val dup = panels.any { q -> isPointInOBB(p.x, p.y, q, 1.0f) && isPointInOBB(q.x, q.y, p, 1.0f) }
            if (dup) p.status = "" else panels.add(p)
        }

        // 2) 每個錶盤只歸一個 panel：中心落在框內的 panel 中取最近的（距離以 panel 大小正規化）
        val members = java.util.IdentityHashMap<Result, MutableList<Result>>()
        panels.forEach { members[it] = mutableListOf() }
        val loose = mutableListOf<Result>()
        for (d in dials) {
            val inside = panels.filter { isPointInOBB(d.x, d.y, it, 1.0f) }
            if (inside.isEmpty()) { loose.add(d); continue }
            val p = inside.minByOrNull { hypot(d.x - it.x, d.y - it.y) / max(it.width, it.height) }!!
            members[p]!!.add(d)
        }

        // 3) 沒被 panel 收走的錶盤：相鄰成組、≥5 個就合成一個 panel（模型漏抓 panel 的補救）
        val meters = panels.map { Pair(it, members[it]!!.toList()) }.toMutableList()
        val synthetic = mutableListOf<Result>()
        for (g in groupLooseDials(loose)) {
            if (g.size < 5) continue
            val top = g.sortedByDescending { it.score }.take(5)
            val l = top.minOf { it.x - it.width / 2 }; val r = top.maxOf { it.x + it.width / 2 }
            val t = top.minOf { it.y - it.height / 2 }; val b = top.maxOf { it.y + it.height / 2 }
            val sp = Result((l + r) / 2, (t + b) / 2, r - l, b - t, "panel",
                top.map { it.score }.average().toFloat(), 0f, top[0].srcWidth, top[0].srcHeight)
            synthetic.add(sp)
            meters.add(Pair(sp, g))
        }

        // 4) 每台電表挑 5 個錶盤（右→左：個十百千萬）
        val chosen = meters.map { (p, cand) ->
            Pair(p, cand.sortedByDescending { it.score }.take(5).sortedByDescending { it.x })
        }

        // 5) 數字/指針歸屬：在「所有電表的所有錶盤」中取最近的，避免相鄰電表互相干擾
        val allPd = chosen.filter { it.second.size == 5 }.flatMap { it.second }
        fun ownerDial(o: Result): Result? = allPd.minByOrNull { d ->
            hypot(o.x - d.x, o.y - d.y) / max(d.width, d.height)
        }

        val usedPtrs = java.util.IdentityHashMap<Result, List<Result>>()
        for ((p, pd) in chosen) {
            if (pd.size != 5) p.status = "無法辨識(圓盤${pd.size}/5)"
            else usedPtrs[p] = readOneMeter(p, pd, ::ownerDial, objs, all)
        }

        // 6) 閱讀順序編號：同一列（y 差小於半個 panel 高）由左而右，列與列由上而下
        val ordered = chosen.map { it.first }.sortedBy { it.y }
        val rows = mutableListOf<MutableList<Result>>()
        for (p in ordered) {
            val last = rows.lastOrNull()
            if (last != null && abs(p.y - last[0].y) < 0.5f * last[0].height) last.add(p) else rows.add(mutableListOf(p))
        }
        var no = 0
        for (row in rows) for (p in row.sortedBy { it.x }) {
            no++
            p.meterNo = no
            chosen.first { it.first === p }.second.forEach { it.meterNo = no }
            usedPtrs[p]?.forEach { it.meterNo = no }
        }
        return synthetic
    }

    /** 單一電表（已挑好 5 個錶盤，右→左）的讀數；回傳用到的指針 */
    private fun readOneMeter(panel: Result, pd: List<Result>, ownerDial: (Result) -> Result?,
                             objs: List<Result>, all: List<Result>): List<Result> {
        fun belongs(o: Result, d: Result) = isPointInOBB(o.x, o.y, d, SEARCH_SCALE) && ownerDial(o) === d

        // 轉向：順逆必定交替，用 5 個錶盤類別多數決決定個位方向（模型偶爾會標錯單一錶盤）
        val votes = pd.withIndex().count { (i, d) -> d.label.contains("clock") == (i % 2 == 0) }
        val unitsCw = votes >= 3

        val digitsAll = objs.filter { it.label.contains("digit") }
        val ptrsOk = objs.filter { isPointer(it) }
        val ptrsAny = all.filter { isPointer(it) }
        val usedPtrs = mutableListOf<Result>()

        val fine = FloatArray(5)
        for (i in 0 until 5) {
            val dial = pd[i]
            val dialDigits = digitsAll.filter { belongs(it, dial) }
            // 錶盤內沒有過門檻的指針 → 退而取錶盤內分數最高的候選
            val pointer = ptrsOk.filter { belongs(it, dial) }.maxByOrNull { it.score }
                ?: ptrsAny.filter { belongs(it, dial) }.maxByOrNull { it.score }
            if (pointer == null) {
                panel.status = "無法辨識(${PLACE[i]}位無指針)"
                return usedPtrs
            }
            usedPtrs.add(pointer)
            val cw = (i % 2 == 0) == unitsCw
            fine[i] = calculateDialFinePos(dial, dialDigits, pointer, cw)
        }

        val digits = IntArray(5)
        // 個位：指針在兩數之間讀較小的數（不是四捨五入）
        digits[0] = floor(fine[0]).toInt().mod(10)
        pd[0].reading = digits[0]
        // 進位校正：D_i = round(F_i - G/10)，G = 已校正的下位連續值（避免 0/10 邊界繞圈）
        var g = fine[0]
        for (i in 1 until 5) {
            digits[i] = (fine[i] - g / 10f).roundToInt().mod(10)
            g = digits[i] + g / 10f
            pd[i].reading = digits[i]
        }
        panel.fullReading = digits.reversedArray().joinToString("")
        panel.status = panel.fullReading!!
        return usedPtrs
    }

    /** 沒有 panel 承載的錶盤：把排成一列、彼此相鄰的錶盤連成一組 */
    private fun groupLooseDials(dials: List<Result>): List<List<Result>> {
        val groups = mutableListOf<List<Result>>()
        val seen: MutableSet<Result> = java.util.Collections.newSetFromMap(java.util.IdentityHashMap())
        for (d in dials.sortedByDescending { it.score }) {
            if (d in seen) continue
            val comp = mutableListOf<Result>(); val stack = ArrayDeque<Result>()
            stack.add(d); seen.add(d)
            while (stack.isNotEmpty()) {
                val a = stack.removeLast(); comp.add(a)
                for (b in dials) {
                    if (b in seen) continue
                    val size = maxOf(a.width, a.height, b.width, b.height)
                    if (abs(a.y - b.y) < 0.5f * size && abs(a.x - b.x) < 1.6f * size) { seen.add(b); stack.add(b) }
                }
            }
            groups.add(comp)
        }
        return groups
    }

    private fun digitValue(label: String): Int =
        Regex("""(\d+)$""").find(label)?.groupValues?.get(1)?.toIntOrNull() ?: -1

    /** 用刻度數字中心擬合圓心（Kasa 最小平方法）當指針轉軸；不合理就用錶盤框中心 */
    private fun fitHub(dial: Result, digits: List<Result>): Pair<Double, Double> {
        val pts = digits.filter { digitValue(it.label) in 0..9 }.map { Pair(it.x.toDouble(), it.y.toDouble()) }
        val size = max(dial.width, dial.height).toDouble()
        val fallback = Pair(dial.x.toDouble(), dial.y.toDouble())
        if (pts.size < 4) return fallback
        // 解 [x y 1]·[D E F]ᵀ = -(x²+y²) 的正規方程 (AᵀA)p = Aᵀb
        val m = Array(3) { DoubleArray(3) }; val v = DoubleArray(3)
        for ((x, y) in pts) {
            val row = doubleArrayOf(x, y, 1.0); val b = -(x * x + y * y)
            for (a in 0..2) { v[a] += row[a] * b; for (c in 0..2) m[a][c] += row[a] * row[c] }
        }
        fun det3(q: Array<DoubleArray>) =
            q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) -
            q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) +
            q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0])
        val det = det3(m)
        if (abs(det) < 1e-9) return fallback
        val sol = DoubleArray(3) { k ->
            val q = Array(3) { r -> DoubleArray(3) { c -> if (c == k) v[r] else m[r][c] } }
            det3(q) / det
        }
        val cx = -sol[0] / 2; val cy = -sol[1] / 2
        val r2 = cx * cx + cy * cy - sol[2]
        if (r2 <= 0) return fallback
        val r = sqrt(r2)
        return if (r > 0.15 * size && r < 0.7 * size && hypot(cx - dial.x, cy - dial.y) < 0.25 * size)
            Pair(cx, cy) else fallback
    }

    /**
     * 回傳指針在 [0,10) 的連續位置。
     * 注意：影像座標 y 朝下，atan2 的角度增加方向 = 畫面上的「順時針」。
     */
    private fun calculateDialFinePos(dial: Result, digits: List<Result>, pointer: Result, clockwise: Boolean): Float {
        val (hx, hy) = fitHub(dial, digits)
        val unit = 2.0 * PI / 10.0
        val dir = if (clockwise) 1.0 else -1.0

        // 用刻度數字推估「0」的角度：digit v 位於 a0 + dir*v*unit
        val est = mutableListOf<Double>()
        for (d in digits) {
            val v = digitValue(d.label)
            if (v !in 0..9) continue
            est.add(atan2(d.y - hy, d.x - hx) - dir * v * unit)
        }
        fun cmean(xs: List<Double>) = atan2(xs.sumOf { sin(it) }, xs.sumOf { cos(it) })
        fun adiff(x: Double, y: Double) = abs(((x - y + PI) % (2 * PI) + 2 * PI) % (2 * PI) - PI)
        var a0 = if (est.isNotEmpty()) cmean(est) else -PI / 2.0  // 沒數字時假設 0 在正上方
        if (est.size >= 3) {
            val good = est.filter { adiff(it, a0) < unit / 2 }  // 剔除偏離超過半格的
            if (good.isNotEmpty()) a0 = cmean(good)
        }

        // 指針方向：細長框用長軸（不受轉軸誤差影響），近正方形框用「轉軸→指針中心」
        val longSide = max(pointer.width, pointer.height).toDouble()
        val shortSide = min(pointer.width, pointer.height).toDouble()
        val pAngle = if (longSide >= AXIS_RATIO * shortSide) {
            val (tx, ty) = pointerTip(pointer, hx, hy)
            atan2(ty - pointer.y, tx - pointer.x)
        } else {
            atan2(pointer.y - hy, pointer.x - hx)
        }
        var diff = (pAngle - a0) * dir
        diff = ((diff % (2 * PI)) + 2 * PI) % (2 * PI)
        return (diff / unit).toFloat() % 10f
    }

    /** 指針 OBB 長軸兩端，取離轉軸較遠的一端當指針尖端 */
    private fun pointerTip(p: Result, cx: Double, cy: Double): Pair<Double, Double> {
        val a = p.angle.toDouble()
        val (hx, hy) = if (p.width >= p.height)
            Pair(cos(a) * p.width / 2, sin(a) * p.width / 2)
        else
            Pair(-sin(a) * p.height / 2, cos(a) * p.height / 2)
        val e1x = p.x + hx; val e1y = p.y + hy
        val e2x = p.x - hx; val e2y = p.y - hy
        val d1 = (e1x - cx).pow(2) + (e1y - cy).pow(2)
        val d2 = (e2x - cx).pow(2) + (e2y - cy).pow(2)
        return if (d1 >= d2) Pair(e1x, e1y) else Pair(e2x, e2y)
    }

    private fun isPointInOBB(px: Float, py: Float, obb: Result, scale: Float): Boolean {
        val dx = px - obb.x
        val dy = py - obb.y
        val cosA = cos(-obb.angle.toDouble())
        val sinA = sin(-obb.angle.toDouble())
        val rx = dx * cosA - dy * sinA
        val ry = dx * sinA + dy * cosA
        val halfW = (obb.width * scale) / 2f
        val halfH = (obb.height * scale) / 2f
        return abs(rx) <= halfW && abs(ry) <= halfH
    }

    /** 同類別 NMS；IoU 用旋轉框四角的外接矩形近似 */
    private fun nms(dets: List<FloatArray>, iouThr: Float): List<FloatArray> {
        val sorted = dets.sortedByDescending { it[4] }
        val boxes = sorted.map { aabb(it) }
        val removed = BooleanArray(sorted.size)
        val keep = mutableListOf<FloatArray>()
        for (i in sorted.indices) {
            if (removed[i]) continue
            keep.add(sorted[i])
            if (keep.size >= 300) break
            for (j in i + 1 until sorted.size) {
                if (!removed[j] && sorted[j][5] == sorted[i][5] && iou(boxes[i], boxes[j]) > iouThr) removed[j] = true
            }
        }
        return keep
    }

    private fun aabb(r: FloatArray): FloatArray {
        val c = abs(cos(r[6])); val s = abs(sin(r[6]))
        val hw = (r[2] * c + r[3] * s) / 2f
        val hh = (r[2] * s + r[3] * c) / 2f
        return floatArrayOf(r[0] - hw, r[1] - hh, r[0] + hw, r[1] + hh)
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        val iw = min(a[2], b[2]) - max(a[0], b[0])
        val ih = min(a[3], b[3]) - max(a[1], b[1])
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        val union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return if (union > 0f) inter / union else 0f
    }

    fun close() {
        session.close()
    }

    companion object {
        private const val TAG = "Predictor"
        // 以下參數 = bench.py 的 L_K+轉向投票（85 張驗證集及格 78/85）
        private const val MIN_CONF = 0.05f     // 保留候選的最低分（給「錶盤內補指針」用）
        private const val DIAL_CONF = 0.20f    // 錶盤門檻
        private const val PTR_CONF = 0.15f     // 指針門檻
        private const val SEARCH_SCALE = 1.3f  // 錶盤內找數字/指針的放大倍率
        private const val AXIS_RATIO = 1.6     // 指針框長/短 ≥ 此值才用長軸方向
        // 兩階段（拍照）
        private const val STAGE2_DIAL_PX = 80f // 錶盤在模型輸入(960)中小於此像素才裁切重跑
        private const val CROP_MARGIN = 1.0f   // 裁切時 panel 四周多留幾個錶盤大小
        private val PLACE = arrayOf("個", "十", "百", "千", "萬")

        /** 從 detect() 結果取出各台電表的 panel（閱讀順序），讀數在 fullReading，失敗原因在 status */
        fun metersOf(results: List<Result>): List<Result> =
            results.filter { it.label.contains("panel") && it.meterNo > 0 }.sortedBy { it.meterNo }
    }
}
