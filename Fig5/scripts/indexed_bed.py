"""Read complete genomic intervals from indexed BGZF bedMethyl files through HTTP byte ranges."""
import gzip
import struct
import zlib


def linear_offsets(index):
    """Extract the tabix virtual offsets for each 16-kb bin from a BGZF-compressed TBI index."""
    data = gzip.decompress(index)
    if data[:4] != b"TBI\x01":
        raise ValueError("The downloaded index is not tabix TBI")
    references, *_, names_len = struct.unpack_from("<8i", data, 4)
    names = data[36:36 + names_len].rstrip(b"\0").decode().split("\0")
    pos = 36 + names_len
    answer = {}
    for name in names[:references]:
        bins, = struct.unpack_from("<i", data, pos)
        pos += 4
        for _ in range(bins):
            _, chunks = struct.unpack_from("<Ii", data, pos)
            pos += 8 + 16 * chunks
        count, = struct.unpack_from("<i", data, pos)
        pos += 4
        answer[name] = struct.unpack_from(f"<{count}Q", data, pos)
        pos += count * 8
    return answer


def interval_rows(session, url, offsets, chrom, start, end):
    bins = offsets[chrom]
    begin = next((v for v in reversed(bins[:(start >> 14) + 1]) if v), 0)
    finish = next((v for v in bins[((end + 16383) >> 14):] if v > begin), 0)
    if not begin or not finish:
        raise ValueError(f"No complete indexed interval for {chrom}:{start}-{end}")
    first, last = begin >> 16, (finish >> 16) + 65535
    response = session.get(url, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
                           stream=True, timeout=(20, 90))
    with response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/"):
            raise IOError("Range response did not match the indexed request")
        data = response.content
    decoded = bytearray()
    pos = 0
    while first + pos <= finish >> 16:
        size = struct.unpack_from("<H", data, pos + 16)[0] + 1
        block = zlib.decompress(data[pos:pos + size], 31)
        decoded.extend(block[(begin & 65535) if pos == 0 else 0:])
        pos += size
    prefix = chrom.encode()
    for row in decoded.splitlines():
        fields = row.split(b"\t")
        if len(fields) == 18 and fields[0] == prefix and start <= int(fields[1]) < end:
            yield fields[3], row + b"\n"
