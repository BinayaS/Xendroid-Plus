package xendroid.compose.companion

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import xendroid.compose.gamepad.ControllerSlots

class CompanionBluetoothTimeoutTest {

    private class FakeStreamServer : CompanionHost.StreamServer {
        override val endpointLabel: String = "Bluetooth (FakeRFCOMM)"
        private val closed = AtomicBoolean(false)
        private val queue = LinkedBlockingQueue<CompanionHost.StreamConn>()
        private val sentinel = object : CompanionHost.StreamConn {
            override val inputStream: InputStream = object : InputStream() {
                override fun read(): Int = -1
            }
            override val outputStream: OutputStream = ByteArrayOutputStream()
            override fun close() {}
        }

        fun enqueue(conn: CompanionHost.StreamConn) {
            queue.put(conn)
        }

        override fun accept(): CompanionHost.StreamConn {
            val next = try {
                queue.take()
            } catch (_: InterruptedException) {
                throw IOException("Server interrupted")
            }
            if (closed.get() || next === sentinel) {
                throw IOException("Server closed")
            }
            return next
        }

        override fun close() {
            if (closed.compareAndSet(false, true)) {
                queue.offer(sentinel)
            }
        }
    }

    /**
     * Simulates an Android BluetoothSocket RFCOMM stream that has no native SO_RCVTIMEO
     * (`supportsNativeReadTimeout == false`) and whose `read()` blocks indefinitely until `close()`.
     */
    private class BlockingBluetoothConn : CompanionHost.StreamConn {
        override val supportsNativeReadTimeout: Boolean = false
        val enteredReadLatch = CountDownLatch(1)
        val exitedReadLatch = CountDownLatch(1)
        val closedLatch = CountDownLatch(1)
        val closed = AtomicBoolean(false)
        private val sink = ByteArrayOutputStream()

        override val inputStream: InputStream = object : InputStream() {
            override fun read(): Int {
                awaitClose()
                throw IOException("RFCOMM socket closed")
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                awaitClose()
                throw IOException("RFCOMM socket closed")
            }

            private fun awaitClose() {
                enteredReadLatch.countDown()
                try {
                    closedLatch.await()
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                } finally {
                    exitedReadLatch.countDown()
                }
            }
        }

        override val outputStream: OutputStream = sink

        override fun close() {
            if (closed.compareAndSet(false, true)) {
                closedLatch.countDown()
            }
        }
    }

    private class PipedBluetoothPair {
        val clientToHostIn = PipedInputStream(4096)
        val clientToHostOut = PipedOutputStream(clientToHostIn)
        val hostToClientIn = PipedInputStream(4096)
        val hostToClientOut = PipedOutputStream(hostToClientIn)
        val closed = AtomicBoolean(false)

        val hostConn: CompanionHost.StreamConn = object : CompanionHost.StreamConn {
            override val supportsNativeReadTimeout: Boolean = false
            override val inputStream: InputStream = clientToHostIn
            override val outputStream: OutputStream = hostToClientOut
            override fun close() {
                if (closed.compareAndSet(false, true)) {
                    runCatching { clientToHostIn.close() }
                    runCatching { hostToClientOut.close() }
                }
            }
        }

        fun closeClient() {
            runCatching { clientToHostOut.close() }
            runCatching { hostToClientIn.close() }
        }
    }

    private fun eventually(what: String, timeoutMs: Long = 1_500, check: () -> Boolean) {
        val end = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < end) {
            if (check()) return
            Thread.sleep(10)
        }
        fail("timed out waiting for: $what")
    }

    @Test fun stalledBluetoothHandshakeIsClosedByWatchdogAndReleasesSlots() {
        val server = FakeStreamServer()
        val slots = ControllerSlots()
        val events = CopyOnWriteArrayList<String>()
        val host = CompanionHost(
            streamServer = server,
            claimSlot = { key, _ -> slots.connectRemote(key) },
            releaseSlot = { key, _ -> slots.disconnect(key) },
            onInput = { _, _ -> },
            onEvent = { events += it },
            timeoutMs = 1_500,
            heartbeatMs = 100,
            handshakeTimeoutMs = 150,
        ).start()

        try {
            // Saturate all handshake slots with stalled RFCOMM connections.
            val stalled = List(CompanionHost.MAX_HANDSHAKES) { BlockingBluetoothConn() }
            val startMs = System.currentTimeMillis()
            stalled.forEach { server.enqueue(it) }

            stalled.forEachIndexed { idx, conn ->
                assertTrue(
                    "Stalled Bluetooth handshake #$idx must be closed by watchdog within 500 ms",
                    conn.closedLatch.await(500, TimeUnit.MILLISECONDS),
                )
            }
            val elapsedMs = System.currentTimeMillis() - startMs
            assertTrue("Watchdog should close stalled streams promptly (took ${elapsedMs}ms)", elapsedMs < 500)
            eventually("timeout event recorded") { events.any { "handshake timed out" in it } }
            assertTrue(host.connected.isEmpty())

            // Verify handshake slots were actually released by completing a valid handshake next.
            val pair = PipedBluetoothPair()
            try {
                server.enqueue(pair.hostConn)
                val challenge = CompanionCodec.read(pair.hostToClientIn) as CompanionMessage.Challenge
                val id = ByteArray(16) { 7 }
                CompanionCodec.write(
                    pair.clientToHostOut,
                    CompanionMessage.Hello(
                        CompanionProtocol.VERSION,
                        id,
                        "BT Phone",
                        CompanionProtocol.proof(host.code, challenge.nonce, id),
                    ),
                )
                assertEquals(CompanionMessage.Welcome(1), CompanionCodec.read(pair.hostToClientIn))
                eventually("valid phone joined after stalled handshakes released") { host.connected.size == 1 }
            } finally {
                pair.closeClient()
            }
        } finally {
            host.close()
        }
    }

    @Test fun validBluetoothHandshakeCancelsWatchdogAndKeepsSessionAlive() {
        val server = FakeStreamServer()
        val slots = ControllerSlots()
        val inputs = CopyOnWriteArrayList<Pair<Int, PadKeys.KeyChange>>()
        val host = CompanionHost(
            streamServer = server,
            claimSlot = { key, _ -> slots.connectRemote(key) },
            releaseSlot = { key, _ -> slots.disconnect(key) },
            onInput = { slot, change -> inputs += slot to change },
            timeoutMs = 5_000,
            heartbeatMs = 200,
            handshakeTimeoutMs = 150,
        ).start()

        val pair = PipedBluetoothPair()
        try {
            server.enqueue(pair.hostConn)
            val challenge = CompanionCodec.read(pair.hostToClientIn) as CompanionMessage.Challenge
            val id = ByteArray(16) { 3 }
            CompanionCodec.write(
                pair.clientToHostOut,
                CompanionMessage.Hello(
                    CompanionProtocol.VERSION,
                    id,
                    "BT Valid",
                    CompanionProtocol.proof(host.code, challenge.nonce, id),
                ),
            )
            assertEquals(CompanionMessage.Welcome(1), CompanionCodec.read(pair.hostToClientIn))
            eventually("client connected") { host.connected.size == 1 }

            // Wait well past handshakeTimeoutMs (150 ms): cancelled watchdog must NOT close session.
            Thread.sleep(320)
            assertFalse("Watchdog must be cancelled after valid handshake", pair.closed.get())
            assertEquals(1, host.connected.size)

            CompanionCodec.write(
                pair.clientToHostOut,
                CompanionMessage.State(1L, PadState(buttons = 0x1000)),
            )
            eventually("input still flows after handshake timeout window") {
                inputs.any { it.first == 1 && it.second == PadKeys.KeyChange(4, true, -1) }
            }
        } finally {
            pair.closeClient()
            host.close()
        }
    }

    @Test fun closingHostClosesActiveBluetoothHandshakesImmediatelyWithoutLeakingThread() {
        val server = FakeStreamServer()
        val slots = ControllerSlots()
        val host = CompanionHost(
            streamServer = server,
            claimSlot = { key, _ -> slots.connectRemote(key) },
            releaseSlot = { key, _ -> slots.disconnect(key) },
            onInput = { _, _ -> },
            timeoutMs = 5_000,
            heartbeatMs = 200,
            // Long timeout ensures the watchdog will NOT fire during this test:
            // CompanionHost.close() itself must close all in-flight Bluetooth handshakes.
            handshakeTimeoutMs = 60_000,
        ).start()

        val activeHandshakes = List(2) { BlockingBluetoothConn() }
        try {
            activeHandshakes.forEach { server.enqueue(it) }
            activeHandshakes.forEachIndexed { idx, conn ->
                assertTrue(
                    "Handshake #$idx should enter blocking RFCOMM read()",
                    conn.enteredReadLatch.await(1_000, TimeUnit.MILLISECONDS),
                )
            }
        } finally {
            host.close()
        }

        activeHandshakes.forEachIndexed { idx, conn ->
            assertTrue(
                "CompanionHost.close() must close in-flight Bluetooth handshake #$idx immediately",
                conn.closedLatch.await(500, TimeUnit.MILLISECONDS),
            )
            assertTrue(
                "Blocked companion-client thread #$idx must unblock and exit promptly",
                conn.exitedReadLatch.await(500, TimeUnit.MILLISECONDS),
            )
        }
    }
}
