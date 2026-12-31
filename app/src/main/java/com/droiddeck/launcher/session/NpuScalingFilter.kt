package com.droiddeck.launcher.session

import android.content.Context
import com.droiddeck.launcher.wayland.WaylandCompositor

/**
 * The NPU scaling filter ([SessionPrefs.UPSCALER_NPU], waylandcomp/src/npu_sr.c). It works on the finished picture, so
 * it needs nothing from the game: Qualcomm's QNN libraries (the phone's own or downloaded by [UpscaleComponent]) or
 * MediaTek's system Neuron / NNAPI runtime on Dimensity 9300+. The compositor scales with FSR 1 until ready.
 */
internal object NpuScalingFilter {
    private val NPU_FILES = setOf(UpscaleComponent.Group.NPU)
    private val folder = NpuFilterFolder(WaylandCompositor::nativeSetNpuUpscalerDir)

    /** Hands the compositor its scaling filter, and the NPU's files with the NPU filter. */
    fun setUpscaler(context: Context, mode: Int) {
        if (mode == SessionPrefs.UPSCALER_NPU) prepare(context.applicationContext) else folder.withdraw()
        WaylandCompositor.nativeSetUpscaler(mode)
    }

    /** Downloads what [mode] needs, for a filter picked before a session. */
    fun fetch(context: Context, mode: Int) {
        if (mode == SessionPrefs.UPSCALER_NPU && UpscaleComponent.scalingFilterNpu()?.systemLibs == false) {
            UpscaleComponent.ensure(context, NPU_FILES)
        }
    }

    private fun prepare(context: Context) {
        val npu = UpscaleComponent.scalingFilterNpu() ?: return folder.withdraw()
        val dir = UpscaleNpuCache.fsr4Dir(context)
        val checked = folder.request(dir.absolutePath, npu)
        if (npu.systemLibs) {
            dir.mkdirs()
            checked(true)
        } else UpscaleComponent.ensure(context, NPU_FILES, onMissing = { checked(false) }, onDone = checked)
    }
}

/**
 * The folder with the NPU's files, which the compositor may only [set] while they are right for the filter as it is
 * chosen now. Only the latest request decides; the same one made again (any change to the effects) keeps the folder
 * in place while it is checked.
 */
internal class NpuFilterFolder(private val set: (String?) -> Unit) {
    private var latest = 0
    private var given: Pair<String, UpscaleComponent.Npu>? = null

    /** The answer to give once the files are checked. */
    @Synchronized fun request(path: String, npu: UpscaleComponent.Npu): (Boolean) -> Unit {
        val wanted = path to npu
        if (given != wanted) clear()
        val request = ++latest
        return { ok -> answer(request, wanted, ok) }
    }

    @Synchronized fun withdraw() {
        latest++
        clear()
    }

    @Synchronized private fun answer(request: Int, wanted: Pair<String, UpscaleComponent.Npu>, ok: Boolean) {
        if (request != latest) return
        if (!ok) return clear()
        given = wanted
        set(wanted.first)
    }

    private fun clear() {
        if (given != null) set(null)
        given = null
    }
}
