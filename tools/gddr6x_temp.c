/* Read-only BAR0 MMIO GDDR6X memory junction temperature reader for NVIDIA Ampere GA102
 * (RTX 3080, RTX 3080 Ti, RTX 3090, RTX 3090 Ti).
 *
 * Reads register 0x0000E2A8 via /sys/bus/pci/devices/<bdf>/resource0 (O_RDONLY, PROT_READ).
 * Zero register writes. Works on Linux kernels (including 6.12+ and 7.0+) with sudo and
 * without needing iomem=relaxed.
 *
 * Credit: Based on the Linux GA102 BAR0 0x0000E2A8 MMIO readout technique popularized by
 * olealgoritme/gddr6 (https://github.com/olealgoritme/gddr6).
 *
 * Build:
 *   gcc -O2 -Wall -Wextra tools/gddr6x_temp.c -o gddr6x_temp
 *
 * Usage:
 *   sudo ./gddr6x_temp                          # Auto-discover all GA102 GDDR6X GPUs
 *   sudo ./gddr6x_temp 0000:01:00.0 0000:41:00.0  # Read specific PCI BDFs
 */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define GA102_GDDR6X_TEMP_REG 0x0000E2A8u
#define MAP_SIZE 0x10000u
#define PCI_VENDOR_NVIDIA 0x10deu

/* Known Ampere GA102 GDDR6X PCI device IDs (RTX 3080 / 3080 Ti / 3090 / 3090 Ti) */
static int is_ga102_gddr6x_device(uint32_t dev_id) {
    switch (dev_id) {
        case 0x2203u: /* RTX 3090 Ti */
        case 0x2204u: /* RTX 3090 */
        case 0x2206u: /* RTX 3080 10GB */
        case 0x2208u: /* RTX 3080 Ti */
        case 0x220au: /* RTX 3080 12GB */
        case 0x2216u: /* RTX 3080 10GB LHR */
            return 1;
        default:
            return 0;
    }
}

static int read_hex_file(const char *path, uint32_t *out) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    unsigned int val = 0;
    int ok = (fscanf(fp, "%x", &val) == 1) ? 0 : -1;
    fclose(fp);
    if (ok == 0) *out = (uint32_t)val;
    return ok;
}

static int read_card(int display_idx, const char *bdf) {
    char path[320];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource0", bdf);
    int fd = open(path, O_RDONLY | O_SYNC);
    if (fd < 0) {
        fprintf(stderr, "GPU %d (%s): open %s failed: %s\n", display_idx, bdf, path, strerror(errno));
        return -1;
    }
    void *base = mmap(NULL, MAP_SIZE, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "GPU %d (%s): mmap resource0 failed: %s\n", display_idx, bdf, strerror(errno));
        close(fd);
        return -1;
    }
    volatile uint32_t *reg = (volatile uint32_t *)((const uint8_t *)base + GA102_GDDR6X_TEMP_REG);
    uint32_t raw = *reg;
    munmap(base, MAP_SIZE);
    close(fd);

    if (raw == 0xffffffffu || raw == 0u) {
        printf("GPU %d (%s): raw=0x%08x (invalid/asleep)\n", display_idx, bdf, raw);
        return -1;
    }
    double temp_c = (double)(raw & 0xfffu) / 32.0;
    printf("GPU %d (%s): GDDR6X_junction=%.1f C (raw=0x%08x)\n", display_idx, bdf, temp_c, raw);
    return 0;
}

static int cmp_str(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

int main(int argc, char **argv) {
    if (argc > 1) {
        int ok = 0;
        for (int i = 1; i < argc; i++) {
            if (read_card(i - 1, argv[i]) == 0) ok++;
        }
        return ok > 0 ? 0 : 1;
    }

    DIR *dir = opendir("/sys/bus/pci/devices");
    if (!dir) {
        perror("opendir /sys/bus/pci/devices");
        return 1;
    }

    char *bdfs[64];
    size_t count = 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL && count < 64) {
        if (ent->d_name[0] == '.') continue;
        char vpath[320], dpath[320];
        uint32_t vendor = 0, device = 0;
        snprintf(vpath, sizeof(vpath), "/sys/bus/pci/devices/%s/vendor", ent->d_name);
        snprintf(dpath, sizeof(dpath), "/sys/bus/pci/devices/%s/device", ent->d_name);
        if (read_hex_file(vpath, &vendor) == 0 && vendor == PCI_VENDOR_NVIDIA &&
            read_hex_file(dpath, &device) == 0 && is_ga102_gddr6x_device(device)) {
            bdfs[count++] = strdup(ent->d_name);
        }
    }
    closedir(dir);

    if (count == 0) {
        fprintf(stderr, "No NVIDIA GA102 GDDR6X GPUs found under /sys/bus/pci/devices.\n");
        return 1;
    }

    qsort(bdfs, count, sizeof(char *), cmp_str);
    int ok = 0;
    for (size_t i = 0; i < count; i++) {
        if (read_card((int)i, bdfs[i]) == 0) ok++;
        free(bdfs[i]);
    }
    return ok > 0 ? 0 : 1;
}
