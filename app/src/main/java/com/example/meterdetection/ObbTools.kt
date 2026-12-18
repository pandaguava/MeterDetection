package com.example.meterdetection

import kotlin.collections.List
import kotlin.collections.mutableListOf

/**
 * obb 用工具類
 */
class ObbTools {
    /**
     * 判斷 point 是否在以 (cx,cy) 為中心、寬w高h、旋轉 angle(rad) 的 OBB 內
     * 做法：把 point 反旋轉到 OBB 的局部座標系，再做 AABB 判斷
     */
    fun isPointInOBB(
        px: Float, py: Float,
        cx: Float, cy: Float,
        w: Float, h: Float,
        angle: Float
    ): Boolean {
        val cos = Math.cos(-angle.toDouble()).toFloat()
        val sin = Math.sin(-angle.toDouble()).toFloat()
        val dx = px - cx
        val dy = py - cy
        val localX = cos * dx - sin * dy
        val localY = sin * dx + cos * dy
        return Math.abs(localX) <= w / 2f && Math.abs(localY) <= h / 2f
    }

    data class Obb(
        val x: Float,//中心 x
        val y: Float,//中心 y
        val width: Float,//寬
        val height: Float,//高
        val label: String,//標籤
        val score: Float,//信心分數
        val angle: Float, //角度
        val srcWidth: Int,   // ← 新增：原始 bitmap 寬
        val srcHeight: Int,   // ← 新增：原始 bitmap 高
        val children: MutableList<Obb> = mutableListOf() //子
    )

    // Predictor.Result 直接擴充轉換
    private fun Predictor.Result.toObb() = Obb(x, y, width, height, label, score, angle, srcWidth, srcHeight)

    // 將符合條件的 children 加入父層
    private fun List<Obb>.attachChildren(candidates: List<Predictor.Result>, vararg prefixes: String) {
        val filtered = candidates.filter { c -> prefixes.any { c.label.startsWith(it) } }
        forEach { parent ->
            filtered
                .filter { isPointInOBB(it.x, it.y, parent.x, parent.y, parent.width, parent.height, parent.angle) }
                .forEach { parent.children.add(it.toObb()) }
        }
    }

    //將 List<Predictor.Result> 轉換成 obb 物件
    fun converToObbs(results: List<Predictor.Result>): List<Obb> {
        // 建立頂層 panel 與 meter_id
        val panels   = results.filter { it.label.startsWith("panel") }.map { it.toObb() }
        val meterIds = results.filter { it.label.startsWith("meter_id") }.map { it.toObb() }

        // panel → clock/back；meter_id → mn_
        panels.attachChildren(results, "clock", "back")
        meterIds.attachChildren(results, "mn")

        // clock/back 子層 → digit/pointer
        panels.forEach { panel ->
            panel.children.attachChildren(results, "digit", "pointer")
        }

        return panels + meterIds
    }

    /**
     * 核心條件判斷：
     * 1. panel (conf>0.5) 框內有 2~3 個 clock/counter (conf>0.5)
     * 2. meter_id (conf>0.5) 框內有 7~8 個 mn_ (conf>0.5)
     */
    private fun shouldAutoSave(results: List<Predictor.Result>, confident: Float=0.5f): Boolean {
        // 只有 panel 和 meter_id 需要 score > 0.5
        val panels  = results.filter { it.label.startsWith("panel")    && it.score > confident }
        val meterId = results.filter { it.label.startsWith("meter_id") && it.score > confident }

        // clock/counter 和 mn_ 不限信心分數
        val clocks = results.filter { it.label.startsWith("clock") || it.label.startsWith("counter") }
        val mns    = results.filter { it.label.startsWith("mn") }

        if (panels.isEmpty() || meterId.isEmpty()) return false

        val panelOk = panels.all { panel ->
            val count = clocks.count { child ->
                isPointInOBB(child.x, child.y, panel.x, panel.y, panel.width, panel.height, panel.angle)
            }
            count in 5..5
        }

        val meterOk = meterId.all { meter ->
            val count = mns.count { child ->
                isPointInOBB(child.x, child.y, meter.x, meter.y, meter.width, meter.height, meter.angle)
            }
            count in 7..8
        }

        return panelOk && meterOk
    }
}