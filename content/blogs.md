---
title: 'Blogs'
date: 2025-05-15
type: landing

design:
  # Section spacing
  spacing: '5rem'

# Page sections
sections:
  - block: collection
    id: blogs
    content:
      title: Research Notes
      count: 0
      filters:
        featured_only: true
        folders: [blog]
    design:
      view: article-grid
      fill_image: false
      columns: 2
      css_class: blogs-index
  - block: collection
    id: coursework
    content:
      title: Coursework
      count: 0
      filters:
        exclude_featured: true
        folders: [blog]
    design:
      view: coursework
      css_class: blogs-index
---
