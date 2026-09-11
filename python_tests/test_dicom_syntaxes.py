"""Independent fixtures for native DICOM RLE, Deflate, BE and nested sequences.

The encoders below use struct/zlib, not the Swift decoder or a vendor decoder.
They validate lossless pixel equivalence, not complete DICOM IOD compliance.
"""
import struct
import zlib

import numpy as np
import pytest

from totalsegmentator._native import call, unpack
from test_dicom_native import LONG_VR, element, frame

SYNTAXES = {'be': '1.2.840.10008.1.2.2', 'deflate': '1.2.840.10008.1.2.1.99',
            'rle': '1.2.840.10008.1.2.5', 'le': '1.2.840.10008.1.2.1'}


def records(raw):
    cursor = 132
    while cursor < len(raw):
        group, tag = struct.unpack_from('<HH', raw, cursor)
        vr = raw[cursor+4:cursor+6].decode()
        header = 12 if vr in LONG_VR else 8
        length = struct.unpack_from('<I' if header == 12 else '<H', raw, cursor+header-4 if header == 12 else cursor+6)[0]
        yield (group, tag), vr, raw[cursor+header:cursor+header+length]
        cursor += header+length


def encoded_element(tag, vr, data, endian='<'):
    if len(data) % 2:
        data += b'\0' if vr in {'UI', 'OB', 'OW'} else b' '
    header = struct.pack(endian+'HH', *tag)+vr.encode()
    header += b'\0\0'+struct.pack(endian+'I', len(data)) if vr in LONG_VR else struct.pack(endian+'H', len(data))
    return header+data


def packbits_row(values, *, replicate=False, noops=False):
    values = bytes(values)
    if replicate and len(set(values)) == 1:
        out = b''.join(bytes([(257-len(values[i:i+128])) % 256, values[i]])
                       for i in range(0, len(values), 128))
    else:
        out = b''.join(bytes([len(values[i:i+128])-1])+values[i:i+128]
                       for i in range(0, len(values), 128))
    return (b'\x80'+out) if noops else out


def rle_frame(values, bits, *, replicate=False, noops=False):
    a = np.asarray(values, dtype=np.uint16)
    segments = []
    for shift in range(bits-8, -1, -8):
        segment = b''.join(packbits_row(((row >> shift) & 255).astype('u1').tobytes(),
                                       replicate=replicate, noops=noops) for row in a)
        if len(segment) % 2:
            segment += b'\0'
        segments.append(segment)
    offsets = [64]
    for previous in segments[:-1]:
        offsets.append(offsets[-1]+len(previous))
    return struct.pack('<16I', len(segments), *(offsets+[0]*(15-len(segments))))+b''.join(segments)


def encapsulate(payload, *, offset_table=b'', delimiter=True):
    chunks = [offset_table, payload]
    out = struct.pack('<HH2sHI', 0x7fe0, 0x10, b'OB', 0, 0xffffffff)
    for chunk in chunks:
        out += struct.pack('<HHI', 0xfffe, 0xe000, len(chunk))+chunk
    if delimiter:
        out += struct.pack('<HHI', 0xfffe, 0xe0dd, 0)
    return out


def transform(raw, syntax, *, rle=None, suffix=b'', offset_table=b''):
    meta, dataset = [], []
    endian = '>' if syntax == 'be' else '<'
    for tag, vr, value in records(raw):
        if tag[0] == 2:
            if tag == (2, 0x10):
                value = SYNTAXES[syntax].encode()
            meta.append(encoded_element(tag, vr, value))
        elif tag == (0x7fe0, 0x10) and syntax == 'rle':
            dataset.append(encapsulate(rle, offset_table=offset_table))
        else:
            if syntax == 'be' and vr in {'US', 'SS', 'OW'}:
                value = np.frombuffer(value, dtype='<u2').astype('>u2').tobytes()
            dataset.append(encoded_element(tag, vr, value, endian))
    dataset = b''.join(dataset)+suffix
    if syntax == 'deflate':
        encoder = zlib.compressobj(wbits=-15)
        dataset = encoder.compress(dataset)+encoder.flush()
        if len(dataset) % 2:
            dataset += b'\0'
    return b'\0'*128+b'DICM'+b''.join(meta)+dataset


@pytest.mark.parametrize('syntax', ['be', 'deflate', 'rle'])
@pytest.mark.parametrize('bits,stored', [(8,8), (16,12), (16,16)])
@pytest.mark.parametrize('signed', [False, True])
def test_lossless_transfer_syntaxes_pixels_and_geometry(tmp_path, syntax, bits, stored, signed):
    root = tmp_path/'dicom'; root.mkdir()
    base = np.arange(15).reshape(3,5)-7
    for z in range(3):
        pixels = base+z
        encoded = (pixels & ((1 << stored)-1)).astype('u2')
        raw = frame(pixels, z=z, allocated=bits, stored=stored, signed=signed, slope=2, intercept=-100)
        (root/f'{2-z}.dcm').write_bytes(transform(raw, syntax, rle=rle_frame(encoded, bits)))
    result = call('read_dicom', path=str(root))
    expect = np.stack([base+z for z in range(3)], axis=-1)
    if not signed:
        expect &= (1 << stored)-1
    np.testing.assert_array_equal(unpack(result['data']), expect.transpose(1,0,2)*2-100)
    np.testing.assert_array_equal(np.array(result['affine']).reshape(4,4),
                                 [[-3,0,0,-10],[0,-2,0,-20],[0,0,4,30],[0,0,0,1]])
    assert result['source']['transfer_syntaxes'] == [SYNTAXES[syntax]]


@pytest.mark.parametrize('columns', [1, 127, 128, 129, 260])
@pytest.mark.parametrize('noops', [False, True])
def test_rle_replicates_at_packet_and_row_boundaries(tmp_path, columns, noops):
    root = tmp_path/'dicom'; root.mkdir()
    base = np.repeat(np.array([0, 255, 4095], dtype='u2')[:, None], columns, axis=1)
    for z in range(2):
        raw = frame(base+z, z=z, signed=False)
        data = rle_frame(base+z,16,replicate=True,noops=noops)
        (root/f'{z}.dcm').write_bytes(transform(raw,'rle',rle=data,offset_table=struct.pack('<I',0)))
    result = unpack(call('read_dicom',path=str(root))['data'])
    np.testing.assert_array_equal(result, np.stack([base,base+1],axis=-1).transpose(1,0,2))


def test_mixed_lossless_syntaxes_within_one_series(tmp_path):
    base = np.arange(12).reshape(3,4)
    for z, syntax in enumerate(SYNTAXES):
        raw = frame(base+z,z=z)
        (tmp_path/f'{z}.dcm').write_bytes(transform(raw,syntax,rle=rle_frame(base+z,16)))
    result = call('read_dicom',path=str(tmp_path))
    assert sorted(result['source']['transfer_syntaxes']) == sorted(SYNTAXES.values())
    np.testing.assert_array_equal(unpack(result['data']),np.stack([base+z for z in range(4)],axis=-1).transpose(1,0,2))


def sequence(*, explicit=True, endian='<', undefined=True, undefined_item=True, nested=False):
    inner = encoded_element((0x20,0x32),'DS',b'999\\999\\999',endian) if explicit else element((0x20,0x32),'DS','999\\999\\999',False)
    if nested:
        inner += sequence(explicit=explicit,endian=endian,undefined=True,undefined_item=True)
    item = struct.pack(endian+'HHI',0xfffe,0xe000,0xffffffff if undefined_item else len(inner))+inner
    if undefined_item:
        item += struct.pack(endian+'HHI',0xfffe,0xe00d,0)
    length = 0xffffffff if undefined else len(item)
    head = struct.pack(endian+'HH',8,0x1110)
    head += b'SQ\0\0'+struct.pack(endian+'I',length) if explicit else struct.pack(endian+'I',length)
    return head+item+(struct.pack(endian+'HHI',0xfffe,0xe0dd,0) if undefined else b'')


@pytest.mark.parametrize('syntax', ['le', 'be', 'deflate', 'implicit'])
@pytest.mark.parametrize('undefined,undefined_item', [(False,False),(False,True),(True,False),(True,True)])
def test_nested_sequences_cannot_replace_top_level_geometry(tmp_path,syntax,undefined,undefined_item):
    suffix = sequence(explicit=syntax!='implicit',endian='>' if syntax=='be' else '<',
                      undefined=undefined,undefined_item=undefined_item,nested=True)
    for z in range(2):
        raw = frame(np.zeros((3,4)),z=z,explicit=syntax!='implicit')
        raw = raw+suffix if syntax=='implicit' else transform(raw,syntax,suffix=suffix)
        (tmp_path/f'{z}.dcm').write_bytes(raw)
    result = call('read_dicom',path=str(tmp_path))
    assert result['affine'][3] == -10


@pytest.mark.parametrize('failure', ['rle_count','rle_offset','rle_unused_offset','rle_truncated','rle_cross_row',
    'rle_trailing','rle_bot','rle_missing_delimiter','deflate_zlib_header','deflate_trailing',
    'sequence_delimiter_length','item_delimiter_length','item_overrun','missing_item_delimiter','depth_limit',
    'patient_mismatch'])
def test_invalid_syntax_payloads_fail_without_output(tmp_path,failure):
    root=tmp_path/'dicom';root.mkdir();base=np.zeros((2,3),dtype='u2')
    for z in range(2):
        (root/f'{z}.dcm').write_bytes(frame(base,z=z))
    raw=frame(base,z=1);suffix=b''
    if failure.startswith('rle_'):
        payload=bytearray(rle_frame(base,16))
        if failure=='rle_count':struct.pack_into('<I',payload,0,3)
        elif failure=='rle_offset':struct.pack_into('<I',payload,4,63)
        elif failure=='rle_unused_offset':struct.pack_into('<I',payload,12,64)
        elif failure=='rle_truncated':payload=payload[:66]
        elif failure=='rle_cross_row':payload[64]=5
        elif failure=='rle_trailing':payload+=b'\x00\x77'
        raw=transform(raw,'rle',rle=payload,offset_table=struct.pack('<I',7) if failure=='rle_bot' else b'')
        if failure=='rle_missing_delimiter':raw=raw[:-8]
    elif failure.startswith('deflate_'):
        raw=transform(raw,'deflate')
        if failure=='deflate_trailing':raw+=b'ab'
        else:
            # Insert RFC1950 wrapper: DICOM requires a raw RFC1951 bitstream.
            meta_end=132+sum(len(encoded_element(k,v,x if k!=(2,16) else SYNTAXES['deflate'].encode())) for k,v,x in records(frame(base,z=1)) if k[0]==2)
            raw=raw[:meta_end]+b'\x78\x9c'+raw[meta_end:]
    elif failure=='patient_mismatch':
        raw=frame(base,z=1,extra={(0x10,0x20):('LO','different')})
    else:
        suffix=sequence()
        if failure=='sequence_delimiter_length':suffix=suffix[:-4]+struct.pack('<I',2)
        elif failure=='item_delimiter_length':suffix=suffix.replace(struct.pack('<HHI',0xfffe,0xe00d,0),struct.pack('<HHI',0xfffe,0xe00d,2))
        elif failure=='missing_item_delimiter':suffix=suffix.replace(struct.pack('<HHI',0xfffe,0xe00d,0),b'')
        elif failure=='item_overrun':
            suffix=bytearray(sequence(undefined=False,undefined_item=False));struct.pack_into('<I',suffix,16,4)
        elif failure=='depth_limit':
            inner=b''
            for _ in range(40):
                item=struct.pack('<HHI',0xfffe,0xe000,len(inner))+inner
                inner=encoded_element((8,0x1110),'SQ',item)
            suffix=inner
        raw+=suffix
    (root/'1.dcm').write_bytes(raw)
    output=tmp_path/'invalid.nii.gz'
    with pytest.raises((ValueError,NotImplementedError,RuntimeError)):
        call('dicom_to_nifti',path=str(root),output=str(output))
    assert not output.exists()
