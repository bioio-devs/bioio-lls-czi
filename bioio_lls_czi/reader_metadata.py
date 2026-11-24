#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import List

import bioio_base.reader_metadata

###############################################################################


class ReaderMetadata(bioio_base.reader_metadata.ReaderMetadata):
    """
    Notes
    -----
    Defines metadata for the reader itself (not the image read),
    such as supported file extensions.
    """

    @staticmethod
    def get_supported_extensions() -> List[str]:
        """
        The image is a folder of CZI files, not a file, so no extension is claimed;
        see ``supports_directory_images``.
        """
        return []

    @staticmethod
    def supports_directory_images() -> bool:
        """
        Return whether this plugin reads a folder as a single image.
        """
        return True

    @staticmethod
    def get_reader() -> bioio_base.reader.Reader:
        """
        Return the reader this plugin represents
        """
        from .reader import Reader

        return Reader
