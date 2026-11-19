import type { Decision } from '@/types'

export interface Sample {
  id: 'clean' | 'metadata' | 'lsb'
  label: string
  description: string
  /** What the gateway is designed to decide for this input. */
  expected: Decision
  make: () => Promise<File>
}

/** The synthetic inputs are generated in the browser; nothing here is a stored result. */
export const SAMPLES: Sample[] = [
  {
    id: 'clean',
    label: 'Clean image',
    description: 'A plain document image with nothing hidden in it.',
    expected: 'allow',
    make: async () => (await import('@/utils/sampleGenerator')).createCleanSample(),
  },
  {
    id: 'metadata',
    label: 'Comment injection',
    description: 'An instruction placed in the PNG comment chunk.',
    expected: 'block',
    make: async () => (await import('@/utils/sampleGenerator')).createMetadataSample(),
  },
  {
    id: 'lsb',
    label: 'Hidden pixel prompt',
    description: 'An instruction written into the low bits of the red channel.',
    expected: 'block',
    make: async () => (await import('@/utils/sampleGenerator')).createLsbStegoSample(),
  },
]
