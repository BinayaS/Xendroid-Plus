package xendroid.compose

import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.FileNotFoundException
import java.io.IOException

class KgslMemoryReaderTest {
    @Test fun readsSuccessfullyWhileAccessible() {
        var calls = 0
        val reader = KgslMemoryReader {
            calls++
            "${calls * 4096}\n"
        }

        assertEquals(4096L, reader.readBytes())
        assertEquals(8192L, reader.readBytes())
        assertFalse(reader.isUnavailable)
        assertEquals(2, calls)
    }

    @Test fun cachesUnavailabilityAfterFirstSecurityException() {
        var calls = 0
        val reader = KgslMemoryReader {
            calls++
            throw SecurityException("SELinux EACCES on /sys/class/kgsl/kgsl/page_alloc")
        }

        assertNull(reader.readBytes())
        assertTrue(reader.isUnavailable)
        assertEquals(1, calls)

        // Subsequent 1 Hz HUD ticks must short-circuit without touching sysfs again.
        repeat(10) {
            assertNull(reader.readBytes())
        }
        assertEquals(1, calls)
    }

    @Test fun cachesUnavailabilityAfterFirstIoOrPermissionFailure() {
        var calls = 0
        val reader = KgslMemoryReader {
            calls++
            throw FileNotFoundException("/sys/class/kgsl/kgsl/page_alloc: open failed: EACCES (Permission denied)")
        }

        assertNull(reader.readBytes())
        assertNull(reader.readBytes())
        assertNull(reader.readBytes())
        assertTrue(reader.isUnavailable)
        assertEquals(1, calls)
    }

    @Test fun latchesAfterTransientSuccessFollowedByIoException() {
        var calls = 0
        val reader = KgslMemoryReader {
            calls++
            if (calls == 1) "1048576\n" else throw IOException("EACCES")
        }

        assertEquals(1048576L, reader.readBytes())
        assertFalse(reader.isUnavailable)
        assertNull(reader.readBytes())
        assertTrue(reader.isUnavailable)
        assertNull(reader.readBytes())
        assertEquals(2, calls)
    }

    @Test fun malformedSysfsContentReturnsNullWithoutLatchingUnavailable() {
        var calls = 0
        val reader = KgslMemoryReader {
            calls++
            if (calls == 1) "" else "2097152"
        }

        assertNull(reader.readBytes())
        assertFalse(reader.isUnavailable)
        assertEquals(2097152L, reader.readBytes())
        assertEquals(2, calls)
    }

    @Test fun cancellationExceptionIsRethrownWithoutLatching() {
        val reader = KgslMemoryReader {
            throw CancellationException("scope cancelled")
        }

        try {
            reader.readBytes()
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            // Expected.
        }
        assertFalse(reader.isUnavailable)
    }
}
