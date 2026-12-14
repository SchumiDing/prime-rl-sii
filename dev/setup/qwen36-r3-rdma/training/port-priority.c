/* Read just the Mellanox per-priority byte counters from the local NIC. */
#include <linux/ethtool.h>
#include <linux/sockios.h>
#include <net/if.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>

int main(int argc, char **argv) {
    if (argc != 2 || strlen(argv[1]) >= IFNAMSIZ) return 1;
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    struct ifreq req = {0};
    strcpy(req.ifr_name, argv[1]);
    struct ethtool_drvinfo info = {.cmd = ETHTOOL_GDRVINFO};
    req.ifr_data = (void *)&info;
    if (ioctl(fd, SIOCETHTOOL, &req) < 0 || !info.n_stats || info.n_stats > 65536) return 2;
    struct ethtool_gstrings *names = calloc(1, sizeof(*names) + info.n_stats * ETH_GSTRING_LEN);
    struct ethtool_stats *values = calloc(1, sizeof(*values) + info.n_stats * sizeof(uint64_t));
    if (!names || !values) return 3;
    names->cmd = ETHTOOL_GSTRINGS;
    names->string_set = ETH_SS_STATS;
    names->len = info.n_stats;
    req.ifr_data = (void *)names;
    if (ioctl(fd, SIOCETHTOOL, &req) < 0 || names->len != info.n_stats) return 4;
    values->cmd = ETHTOOL_GSTATS;
    values->n_stats = info.n_stats;
    req.ifr_data = (void *)values;
    if (ioctl(fd, SIOCETHTOOL, &req) < 0 || values->n_stats != info.n_stats) return 5;
    for (unsigned i = 0; i < info.n_stats; i++) {
        char label[ETH_GSTRING_LEN + 1] = {0};
        memcpy(label, names->data + ETH_GSTRING_LEN * i, ETH_GSTRING_LEN);
        if (strstr(label, "prio") && strstr(label, "bytes"))
            printf("%s %llu\n", label, (unsigned long long)values->data[i]);
    }
    return 0;
}
