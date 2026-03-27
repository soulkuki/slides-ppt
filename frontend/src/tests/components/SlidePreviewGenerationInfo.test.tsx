import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { vi } from 'vitest'
import { SlidePreview } from '@/pages/SlidePreview'

const mockSyncProject = vi.fn()
const mockRestoreActiveTasks = vi.fn()

vi.mock('@/store/useProjectStore', () => ({
  useProjectStore: () => ({
    currentProject: {
      id: 'project-1',
      pages: [
        {
          id: 'page-1',
          page_id: 'page-1',
          order_index: 0,
          outline_content: { title: '封面', points: [] },
          generated_image_path: '/files/project-1/pages/page.png',
          status: 'COMPLETED',
          generation_debug_info: {
            text_model_used: null,
            text_model_used_in_this_run: false,
            configured_text_model: 'gemini-3-flash-preview',
            image_model_used: 'gemini-2.5-flash-image',
            image_prompt: 'draw spring flowers',
            image_model_response_summary: 'The model returned an image result without additional text explanation.',
          },
        },
      ],
      status: 'COMPLETED',
      created_at: '2026-03-27T00:00:00',
      updated_at: '2026-03-27T00:00:00',
    },
    syncProject: mockSyncProject,
    generateImages: vi.fn(),
    editPageImage: vi.fn(),
    deletePageById: vi.fn(),
    updatePageLocal: vi.fn(),
    isGlobalLoading: false,
    taskProgress: {},
    pageGeneratingTasks: {},
    warningMessage: null,
  }),
}))

vi.mock('@/store/useExportTasksStore', () => ({
  useExportTasksStore: () => ({
    addTask: vi.fn(),
    pollTask: vi.fn(),
    tasks: [],
    restoreActiveTasks: mockRestoreActiveTasks,
  }),
}))

vi.mock('@/api/endpoints', async () => {
  const actual = await vi.importActual<any>('@/api/endpoints')
  return {
    ...actual,
    listUserTemplates: vi.fn().mockResolvedValue({ data: { templates: [] } }),
    getPageImageVersions: vi.fn().mockResolvedValue({ data: { versions: [] } }),
    getSettings: vi.fn().mockResolvedValue({ data: { image_resolution: '2K' } }),
  }
})

vi.mock('@/api/client', () => ({
  getImageUrl: vi.fn(() => '/mock-image.png'),
}))

describe('SlidePreview generation info panel', () => {
  test('shows compact generation info when toggled open', async () => {
    const user = userEvent.setup()

    render(
      <MemoryRouter initialEntries={['/project/project-1/preview']}>
        <Routes>
          <Route path="/project/:projectId/preview" element={<SlidePreview />} />
        </Routes>
      </MemoryRouter>
    )

    expect(await screen.findByText(/查看生成信息|View Generation Info/)).toBeInTheDocument()

    await user.click(screen.getByText(/查看生成信息|View Generation Info/))

    expect(screen.getByRole('heading', { name: /本页生成信息|Generation Info/ })).toBeInTheDocument()
    expect(screen.getByText(/本次批量图片生成未使用文本模型|did not use the text model/)).toBeInTheDocument()
    expect(screen.getByText('gemini-2.5-flash-image')).toBeInTheDocument()
    expect(screen.getByText('draw spring flowers')).toBeInTheDocument()
  })
})
