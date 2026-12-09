class Decoder():
    """
    Base class of all decoders, guaranteeing a decode function.
    """
    def __init__(self):
        """
        Nothing to initiate.
        """

    # decoding
    def decode(self, syndromes):
        """
        Decodes a batch of syndromes, raises an error since the base class implements no decoder.

        PARAMETERS
            syndromes (csr_matrix): a batch of syndromes, shape (size of the batch, size of a single syndrome)
        """
        raise ValueError("Decoding function is not implemented.")
