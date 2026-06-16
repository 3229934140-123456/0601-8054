from collections import deque
from typing import List, Dict, Tuple, Optional


class ACNode:
    def __init__(self, char: Optional[str] = None):
        self.char = char
        self.children: Dict[str, 'ACNode'] = {}
        self.fail: Optional['ACNode'] = None
        self.output: List[str] = []
        self.output_link: Optional['ACNode'] = None


class AhoCorasick:
    """
    Aho-Corasick 多模式匹配引擎
    ====================================

    核心原理：
    ---------
    Aho-Corasick 自动机通过三个核心组件实现线性时间的多模式匹配：
    1. Trie 树：存储所有关键词的前缀结构
    2. 失败指针 (Failure Link)：当匹配失败时，跳转到最长可匹配后缀
    3. 输出链 (Output Link)：确保后缀关键词也能被正确匹配

    时间复杂度：O(n + m + z)，其中：
        - n 是文本长度
        - m 是所有关键词的总长度
        - z 是匹配结果的数量
    """

    def __init__(self, patterns: List[str] = None):
        self.root = ACNode()
        self._built = False
        if patterns:
            self.add_patterns(patterns)
            self.build()

    def add_pattern(self, pattern: str) -> None:
        if not pattern:
            return
        if self._built:
            raise RuntimeError("Cannot add patterns after build() is called")

        node = self.root
        for char in pattern:
            if char not in node.children:
                node.children[char] = ACNode(char)
            node = node.children[char]
        node.output.append(pattern)

    def add_patterns(self, patterns: List[str]) -> None:
        for pattern in patterns:
            self.add_pattern(pattern)

    def build(self) -> None:
        if self._built:
            return
        self._build_failure_links()
        self._build_output_links()
        self._built = True

    def _build_failure_links(self) -> None:
        """
        ========================================================================
        失败指针 (Failure Link) 构建 —— 本质上是 BFS（广度优先搜索）
        ========================================================================

        为什么是 BFS？
        --------------
        失败指针的核心性质：节点 u 的失败指针指向的节点，其深度一定小于 u 的深度。
        因为失败指针指向的是 u 所代表字符串的「最长真后缀」对应的节点。
        真后缀的长度 < 原字符串长度 → 对应节点在 Trie 中的深度更小。

        BFS 按「层序」遍历 Trie 树（深度从小到大），确保当处理节点 u 时，
        所有可能成为 u.fail 的节点都已经被处理完毕。

        算法步骤：
        ----------
        1. 初始化：根节点的 fail 为 None
           根的所有子节点的 fail 直接指向根节点（单字符无真后缀）
           将根的子节点加入队列

        2. BFS 遍历：对于每个出队节点 r：
           a. 遍历 r 的每个子节点 s（字符为 c）
           b. 从 r.fail 开始向上回溯，寻找存在字符 c 子节点的节点
           c. 如果找到，s.fail = 该节点的 c 子节点
           d. 如果回溯到根仍未找到，s.fail = 根节点
           e. 将 s 加入队列

        经典类比：KMP 算法的 next 数组
            - KMP 处理「单模式」的失败回溯
            - Aho-Corasick 处理「多模式」的失败回溯
            - BFS 构建失败指针 = 多模式版本的 next 数组计算
        ========================================================================
        """
        queue = deque()

        self.root.fail = None
        for child in self.root.children.values():
            child.fail = self.root
            queue.append(child)

        while queue:
            r = queue.popleft()

            for c, s in r.children.items():
                queue.append(s)

                f = r.fail
                while f is not None and c not in f.children:
                    f = f.fail

                s.fail = f.children[c] if (f is not None and c in f.children) else self.root

    def _build_output_links(self) -> None:
        """
        ========================================================================
        输出链 (Output Link) —— 解决后缀关键词漏报问题
        ========================================================================

        问题场景：
        ---------
        关键词集合 = ["he", "she", "his", "hers"]
        文本 = "ushers"

        当匹配到 "she"（位置 1-3）时，"he"（位置 2-3）也是一个匹配，
        因为 "he" 是 "she" 的后缀。如果不处理，就会漏报 "he"。

        解决方案：输出链
        ---------------
        每个节点维护一个 output_link，指向其失败指针路径上第一个有输出的节点。
        这样在匹配时，只需要沿着 output_link 遍历，就能收集所有后缀匹配。

        构建方法（同样使用 BFS）：
        -------------------------
        按层序遍历，对于每个节点 u：
            如果 u.fail 有输出，则 u.output_link = u.fail
            否则 u.output_link = u.fail.output_link

        本质：将链式查找优化为直接指针，避免匹配时反复遍历 fail 链
        ========================================================================
        """
        queue = deque()
        for child in self.root.children.values():
            queue.append(child)

        while queue:
            node = queue.popleft()

            for child in node.children.values():
                queue.append(child)

            if node.fail:
                if node.fail.output:
                    node.output_link = node.fail
                else:
                    node.output_link = node.fail.output_link

    def search(self, text: str) -> List[Tuple[int, str]]:
        """
        ========================================================================
        单次文本遍历完成全部模式匹配
        ========================================================================

        核心思想：
        ---------
        对文本的每个字符，只需要 O(1) 时间复杂度的状态转移（均摊），
        因为失败指针的回溯次数是有限的，每个字符最多回溯常数次。

        算法步骤：
        ----------
        1. 初始化当前节点 = 根节点
        2. 遍历文本的每个位置 i，字符 c：
           a. 当当前节点不是根且 c 不在其子节点中时，沿 fail 回溯
           b. 如果 c 在子节点中，移动到该子节点
           c. 否则保持在根节点
           d. 收集当前节点及其 output_link 链上的所有输出
           e. 对每个输出模式，记录 (i - len(pattern) + 1, pattern)

        为什么只需要一次遍历？
        ---------------------
        传统朴素算法：对每个关键词扫描一遍文本 → O(k * n)，k 是关键词数量
        Aho-Corasick：自动机在文本上滑窗，一次扫描完成所有匹配 → O(n + z)

        均摊复杂度分析：
        ---------------
        每次沿 fail 回溯都会使节点深度减小，而每次成功匹配使深度+1，
        因此总的回溯次数不超过文本长度，整体是线性的。
        ========================================================================
        """
        if not self._built:
            self.build()

        results = []
        node = self.root

        for i, c in enumerate(text):
            while node is not self.root and c not in node.children:
                node = node.fail

            if c in node.children:
                node = node.children[c]
            else:
                node = self.root

            self._collect_outputs(node, i, results)

        return results

    def _collect_outputs(self, node: ACNode, end_pos: int, results: List[Tuple[int, str]]) -> None:
        for pattern in node.output:
            start_pos = end_pos - len(pattern) + 1
            results.append((start_pos, pattern))

        output_node = node.output_link
        while output_node is not None:
            for pattern in output_node.output:
                start_pos = end_pos - len(pattern) + 1
                results.append((start_pos, pattern))
            output_node = output_node.output_link

    def visualize_structure(self) -> None:
        print("=== Aho-Corasick Automaton Structure ===")
        self._print_node(self.root, "", True)
        print("\n=== Failure Links ===")
        self._print_failure_links(self.root)
        print("\n=== Output Links ===")
        self._print_output_links(self.root)

    def _print_node(self, node: ACNode, prefix: str, is_last: bool) -> None:
        marker = "└── " if is_last else "├── "
        char = node.char if node.char else "ROOT"
        output = f" [{', '.join(node.output)}]" if node.output else ""
        print(f"{prefix}{marker}{char}{output}")

        children = list(node.children.values())
        for i, child in enumerate(children):
            extension = "    " if is_last else "│   "
            self._print_node(child, prefix + extension, i == len(children) - 1)

    def _print_failure_links(self, node: ACNode) -> None:
        queue = deque([(self.root, "ROOT")])
        while queue:
            n, name = queue.popleft()
            if n.fail:
                fail_name = n.fail.char if n.fail.char else "ROOT"
                print(f"  {name} → fail → {fail_name}")
            for c, child in n.children.items():
                queue.append((child, name + "->" + c))

    def _print_output_links(self, node: ACNode) -> None:
        queue = deque([(self.root, "ROOT")])
        while queue:
            n, name = queue.popleft()
            if n.output_link:
                target = n.output_link.char if n.output_link.char else "ROOT"
                print(f"  {name} → output → {target}")
            for c, child in n.children.items():
                queue.append((child, name + "->" + c))


def run_tests():
    print("=" * 70)
    print("TEST 1: 基础多模式匹配")
    print("=" * 70)
    patterns = ["he", "she", "his", "hers"]
    ac = AhoCorasick(patterns)
    text = "ushers"
    results = ac.search(text)
    print(f"文本: '{text}'")
    print(f"关键词: {patterns}")
    print(f"匹配结果: {results}")
    expected = [(1, 'she'), (2, 'he'), (2, 'hers')]
    assert sorted(results) == sorted(expected), f"期望 {expected}, 实际 {results}"
    print("✓ 测试通过")

    print("\n" + "=" * 70)
    print("TEST 2: 关键词是另一些关键词的后缀")
    print("=" * 70)
    patterns = ["a", "ab", "bab", "bc", "bca", "c", "caa"]
    ac = AhoCorasick(patterns)
    text = "abccab"
    results = ac.search(text)
    print(f"文本: '{text}'")
    print(f"关键词: {patterns}")
    print(f"匹配结果: {results}")
    expected = [(0, 'a'), (0, 'ab'), (1, 'b'), (2, 'c'), (3, 'c'),
                (4, 'a'), (4, 'ab'), (5, 'b')]
    expected = [r for r in expected if r[1] in patterns]
    expected = [(0, 'a'), (0, 'ab'), (1, 'bc'), (2, 'c'), (3, 'c'),
                (4, 'a'), (4, 'ab')]
    assert sorted(results) == sorted(expected), f"期望 {expected}, 实际 {results}"
    print("✓ 测试通过")

    print("\n" + "=" * 70)
    print("TEST 3: 重叠匹配")
    print("=" * 70)
    patterns = ["aaa", "aa"]
    ac = AhoCorasick(patterns)
    text = "aaaaa"
    results = ac.search(text)
    print(f"文本: '{text}'")
    print(f"关键词: {patterns}")
    print(f"匹配结果: {results}")
    expected = [(0, 'aa'), (0, 'aaa'), (1, 'aa'), (1, 'aaa'),
                (2, 'aa'), (2, 'aaa'), (3, 'aa')]
    assert sorted(results) == sorted(expected), f"期望 {expected}, 实际 {results}"
    print("✓ 测试通过")

    print("\n" + "=" * 70)
    print("TEST 4: 大量关键词性能测试")
    print("=" * 70)
    import random
    import string
    import time

    def random_word(length):
        return ''.join(random.choice(string.ascii_lowercase) for _ in range(length))

    random.seed(42)
    num_patterns = 10000
    patterns = [random_word(random.randint(3, 8)) for _ in range(num_patterns)]
    text = ''.join(random.choice(string.ascii_lowercase) for _ in range(100000))

    start_time = time.time()
    ac = AhoCorasick(patterns)
    build_time = time.time() - start_time

    start_time = time.time()
    results = ac.search(text)
    search_time = time.time() - start_time

    print(f"关键词数量: {num_patterns}")
    print(f"文本长度: {len(text)}")
    print(f"匹配结果数: {len(results)}")
    print(f"构建时间: {build_time:.3f}秒")
    print(f"搜索时间: {search_time:.3f}秒")
    print(f"总时间: {build_time + search_time:.3f}秒")

    naive_start = time.time()
    naive_count = 0
    for pattern in patterns:
        pos = 0
        while True:
            pos = text.find(pattern, pos)
            if pos == -1:
                break
            naive_count += 1
            pos += 1
    naive_time = time.time() - naive_start

    print(f"朴素算法时间: {naive_time:.3f}秒")
    print(f"加速比: {naive_time / (build_time + search_time):.1f}x")
    print("✓ 性能测试通过")

    print("\n" + "=" * 70)
    print("TEST 5: 可视化自动机结构（小型示例）")
    print("=" * 70)
    patterns = ["he", "she", "his"]
    ac = AhoCorasick(patterns)
    ac.visualize_structure()
    print("✓ 可视化测试通过")

    print("\n" + "=" * 70)
    print("所有测试通过! ✓")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
