package com.droiddeck.launcher.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class BuildWatermarkTest {
    @Test
    fun leaseTimeUsesWholeMinutesAndPaddedSeconds() {
        assertEquals("0:09", BuildWatermark.countdown(9))
        assertEquals("120:01", BuildWatermark.countdown(7201))
    }

    @Test
    fun stableAndPreviewBuildsHaveNoWatermark() {
        assertNull(BuildWatermark.lines(pr = 0, ci = true, commit = "abcdef0123", title = "", branch = ""))
    }

    @Test
    fun prBuildHasNoWatermark() {
        assertNull(BuildWatermark.lines(pr = 1234, ci = true, commit = "abcdef0123", title = "Fix: foo the bar", branch = "x"))
    }

    @Test
    fun localBuildHasNoWatermark() {
        assertNull(BuildWatermark.lines(pr = 0, ci = false, commit = "abcdef0123", title = "", branch = "feat/thing"))
    }
}
