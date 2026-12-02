package xendroid.compose.driver

import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import xendroid.compose.archive.ArchiveFiles

class DriverPackageInstallerTest {
    @get:Rule val folder = TemporaryFolder()
    private fun elf(marker: Byte): ByteArray = ByteArray(128).apply {
        this[0] = 0x7f; this[1] = 'E'.code.toByte(); this[2] = 'L'.code.toByte(); this[3] = 'F'.code.toByte()
        this[4] = 2; this[5] = 1; this[6] = 1; this[16] = 3; this[18] = 183.toByte(); this[80] = marker
    }
    private fun zip(bytes: ByteArray, libraryName: String = "libvulkan.so", path: String = "libvulkan.so"): File = folder.newFile().also { f ->
        ZipOutputStream(f.outputStream()).use {
            it.putNextEntry(ZipEntry("meta.json")); it.write("{\"libraryName\":\"$libraryName\"}".toByteArray()); it.closeEntry()
            it.putNextEntry(ZipEntry(path)); it.write(bytes); it.closeEntry()
        }
    }
    @Test fun importsAreImmutableAndSameArchiveIsReusedOnlyIfVerified() {
        val installer = DriverPackageInstaller(folder.newFolder())
        val archive = zip(elf(1))
        val first = installer.install(archive, ArchiveFiles.sha256(archive))
        assertTrue(first.verifiedDownload)
        assertEquals(first.library, installer.install(archive).library)
        val second = installer.install(zip(elf(2)))
        assertNotEquals(first.library.parent, second.library.parent)
        assertArrayEquals(elf(1), first.library.readBytes())
    }
    @Test fun wrongAbiDigestAndUnsafeMetadataCannotInstall() {
        for (archive in listOf(zip(elf(1).apply { this[18] = 62 }), zip(elf(1), "../libvulkan.so"))) {
            val root = folder.newFolder()
            assertThrows(IllegalArgumentException::class.java) { DriverPackageInstaller(root).install(archive) }
            assertFalse(root.listFiles()!!.any { it.isDirectory })
        }
        assertThrows(IllegalArgumentException::class.java) { DriverPackageInstaller(folder.newFolder()).install(zip(elf(1)), "0".repeat(64)) }
    }
    @Test fun interruptedExtractionLeavesInstalledDriverUntouched() {
        val root = folder.newFolder()
        val installer = DriverPackageInstaller(root)
        val previous = installer.install(zip(elf(1)))
        var calls = 0
        assertThrows(java.io.IOException::class.java) {
            installer.install(zip(elf(2))) { if (++calls == 3) throw java.io.IOException("cancel") }
        }
        assertArrayEquals(elf(1), previous.library.readBytes())
        assertFalse(root.listFiles()!!.any { it.name.startsWith(".install-") })
    }
    @Test fun nestedFolderWithWindowsPathsAndHelperSosInstallsAndRejectsNestedEscape() {
        val nestedZip = folder.newFile().also { f ->
            ZipOutputStream(f.outputStream()).use { zip ->
                zip.putNextEntry(ZipEntry("./")); zip.closeEntry()
                zip.putNextEntry(ZipEntry("ExynosTools_V2.0\\meta.json"))
                zip.write("{\"libraryName\":\"vulkan.xclipse.so\"}".toByteArray())
                zip.closeEntry()
                zip.putNextEntry(ZipEntry("ExynosTools_V2.0\\vulkan.xclipse.so"))
                zip.write(elf(9))
                zip.closeEntry()
                zip.putNextEntry(ZipEntry("ExynosTools_V2.0\\libhelper.so"))
                zip.write(elf(10))
                zip.closeEntry()
            }
        }
        val installed = DriverPackageInstaller(folder.newFolder()).install(nestedZip)
        assertEquals("vulkan.xclipse.so", installed.library.name)
        assertArrayEquals(elf(9), installed.library.readBytes())

        val nestedEscape = folder.newFile().also { f ->
            ZipOutputStream(f.outputStream()).use { zip ->
                zip.putNextEntry(ZipEntry("sub/meta.json"))
                zip.write("{\"libraryName\":\"../libvulkan.so\"}".toByteArray())
                zip.closeEntry()
                zip.putNextEntry(ZipEntry("libvulkan.so"))
                zip.write(elf(3))
                zip.closeEntry()
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            DriverPackageInstaller(folder.newFolder()).install(nestedEscape)
        }
    }

    private fun customZip(vararg entries: Pair<String, ByteArray>): File = folder.newFile().also { f ->
        ZipOutputStream(f.outputStream()).use { zip ->
            for ((name, bytes) in entries) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(bytes)
                zip.closeEntry()
            }
        }
    }

    @Test fun metaWithoutLibraryNameFallsBackToSingleValidArm64Library() {
        val rootFallbackZip = customZip(
            "meta.json" to "{\"name\":\"ExynosTools\",\"driverVersion\":\"2.0\"}".toByteArray(),
            "vulkan.xclipse.so" to elf(11),
        )
        val rootInstalled = DriverPackageInstaller(folder.newFolder()).install(rootFallbackZip)
        assertEquals("vulkan.xclipse.so", rootInstalled.library.name)
        assertArrayEquals(elf(11), rootInstalled.library.readBytes())

        val nestedFallbackZip = customZip(
            "ExynosTools_V2.0/meta.json" to "{\"name\":\"ExynosTools\",\"libraryName\":\"\"}".toByteArray(),
            "ExynosTools_V2.0/vulkan.xclipse.so" to elf(12),
        )
        val nestedInstalled = DriverPackageInstaller(folder.newFolder()).install(nestedFallbackZip)
        assertEquals("vulkan.xclipse.so", nestedInstalled.library.name)
        assertArrayEquals(elf(12), nestedInstalled.library.readBytes())

        val stageFallbackZip = customZip(
            "metadata/meta.json" to "{\"name\":\"ExynosTools\"}".toByteArray(),
            "libs/vulkan.xclipse.so" to elf(13),
        )
        val stageInstalled = DriverPackageInstaller(folder.newFolder()).install(stageFallbackZip)
        assertEquals("vulkan.xclipse.so", stageInstalled.library.name)
        assertArrayEquals(elf(13), stageInstalled.library.readBytes())

        // Fallback still enforces validateArm64Library on the discovered .so.
        val wrongAbiFallbackZip = customZip(
            "meta.json" to "{\"name\":\"ExynosTools\"}".toByteArray(),
            "vulkan.xclipse.so" to elf(14).apply { this[18] = 62 },
        )
        val wrongAbiRoot = folder.newFolder()
        assertThrows(IllegalArgumentException::class.java) {
            DriverPackageInstaller(wrongAbiRoot).install(wrongAbiFallbackZip)
        }
        assertFalse(wrongAbiRoot.listFiles()!!.any { it.isDirectory })
    }

    @Test fun metaWithoutLibraryNameRejectsZeroOrAmbiguousMultipleLibraries() {
        val twoSosZip = customZip(
            "meta.json" to "{\"name\":\"ExynosTools\"}".toByteArray(),
            "vulkan.xclipse.so" to elf(21),
            "libhelper.so" to elf(22),
        )
        val twoSosRoot = folder.newFolder()
        val ambiguousError = assertThrows(IllegalStateException::class.java) {
            DriverPackageInstaller(twoSosRoot).install(twoSosZip)
        }
        assertTrue(ambiguousError.message!!.contains("Missing libraryName in meta.json"))
        assertTrue(ambiguousError.message!!.contains("ambiguous"))
        assertFalse(twoSosRoot.listFiles()!!.any { it.isDirectory })

        val noSoZip = customZip(
            "meta.json" to "{\"name\":\"ExynosTools\"}".toByteArray(),
            "README.txt" to "notes".toByteArray(),
        )
        val noSoRoot = folder.newFolder()
        val missingError = assertThrows(IllegalStateException::class.java) {
            DriverPackageInstaller(noSoRoot).install(noSoZip)
        }
        assertTrue(missingError.message!!.contains("Missing libraryName in meta.json"))
        assertFalse(noSoRoot.listFiles()!!.any { it.isDirectory })
    }

    @Test fun metaWithExplicitLibraryNameContinuesPreferringConfiguredLibrary() {
        val explicitZip = customZip(
            "meta.json" to "{\"libraryName\":\"vulkan.preferred.so\"}".toByteArray(),
            "vulkan.preferred.so" to elf(31),
            "libhelper.so" to elf(32),
        )
        val installed = DriverPackageInstaller(folder.newFolder()).install(explicitZip)
        assertEquals("vulkan.preferred.so", installed.library.name)
        assertArrayEquals(elf(31), installed.library.readBytes())

        // All .so files in the package (including helpers) still undergo ARM64 ELF validation.
        val badHelperZip = customZip(
            "meta.json" to "{\"libraryName\":\"vulkan.preferred.so\"}".toByteArray(),
            "vulkan.preferred.so" to elf(33),
            "libhelper.so" to elf(34).apply { this[18] = 62 },
        )
        assertThrows(IllegalArgumentException::class.java) {
            DriverPackageInstaller(folder.newFolder()).install(badHelperZip)
        }
    }
}
