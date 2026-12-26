using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const BindingFlags InstanceFields = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    /// <summary>Checks a compile-time condition; throws <see cref="InvalidOperationException"/> if false on the host.</summary>
    /// <param name="condition">The condition that must hold.</param>
    /// <param name="message">The diagnostic message used when <paramref name="condition"/> is false.</param>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="InvalidOperationException"/> when <paramref name="condition"/> is false).</para>
    /// <para>Source: C++20 standard, [dcl.pre] (<c>static_assert</c>).</para>
    /// </remarks>
    [CudaName("static_assert")]
    public static void static_assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    /// <summary>Computes CUDA's <c>sizeof(T)</c>, honoring <see cref="CudaAlignAttribute"/> and <see cref="CudaNoUniqueAddressAttribute"/>.</summary>
    /// <typeparam name="T">The unmanaged type to measure.</typeparam>
    /// <remarks>
    /// <para>Result: exact for primitives, enums, <see cref="CLong"/>, <see cref="CudaWChar"/>, aligned structs, and empty <c>[[no_unique_address]]</c> fields.</para>
    /// <para>Source: C++20 standard, [expr.sizeof] and [dcl.attr.nouniqueaddr]; CUDA Programming Guide, "__align__".</para>
    /// </remarks>
    [CudaName("sizeof")]
    public static int @sizeof<T>()
        where T : unmanaged =>
        ContainsCudaLayoutAttribute(typeof(T))
            ? ComputeLayout(typeof(T)).Size
            : MeasureRuntimeLayoutCore<T>().Size;

    /// <summary>Returns the UTF-8 bytes of the calling function's name (CUDA/C++ <c>__func__</c>).</summary>
    /// <param name="member">Supplied automatically by the compiler via <see cref="CallerMemberNameAttribute"/>.</param>
    /// <remarks>
    /// <para>Result: exact UTF-8 encoding of <paramref name="member"/> without a null terminator.</para>
    /// <para>Source: C++20 standard, [dcl.fct.def.general] (<c>__func__</c>).</para>
    /// </remarks>
    [CudaName("__func__")]
    public static ReadOnlySpan<byte> __func__([CallerMemberName] string member = "") =>
        Encoding.UTF8.GetBytes(member);

    /// <summary>Reports whether <typeparamref name="T"/> is a standard-layout type (<c>std::is_standard_layout_v&lt;T&gt;</c>).</summary>
    /// <typeparam name="T">The unmanaged type to inspect.</typeparam>
    /// <remarks>
    /// <para>Result: exact for unmanaged C# types (ignores internal <c>Alignment&lt;T&gt;</c> helper fields).</para>
    /// <para>Source: C++20 standard, [meta.unary.prop] and [class.prop].</para>
    /// </remarks>
    [CudaName("std::is_standard_layout_v")]
    public static bool is_standard_layout<T>()
        where T : unmanaged => IsStandardLayoutCore(typeof(T));

    /// <summary>Reports whether <typeparamref name="T"/> and <typeparamref name="TOther"/> are layout-compatible (<c>std::is_layout_compatible_v&lt;T, TOther&gt;</c>).</summary>
    /// <typeparam name="T">The first unmanaged type.</typeparam>
    /// <typeparam name="TOther">The second unmanaged type.</typeparam>
    /// <remarks>
    /// <para>Result: exact for unmanaged C# types (ignores internal <c>Alignment&lt;T&gt;</c> helper fields).</para>
    /// <para>Source: C++20 standard, [meta.rel] and [basic.types.general].</para>
    /// </remarks>
    [CudaName("std::is_layout_compatible_v")]
    public static bool is_layout_compatible<T, TOther>()
        where T : unmanaged
        where TOther : unmanaged => IsLayoutCompatibleCore(typeof(T), typeof(TOther));

    private static (int Size, int Alignment) ComputeLayout(Type type)
    {
        var explicitAlign = type.GetCustomAttribute<CudaAlignAttribute>(inherit: false)?.Bytes ?? 0;
        if (TryMeasureLeafLayout(type, out var leaf))
        {
            var align = Math.Max(leaf.Alignment, explicitAlign);
            return (AlignUp(leaf.Size, align), align);
        }

        var inlineArray = type.GetCustomAttribute<InlineArrayAttribute>(inherit: false);
        var fields = type.GetFields(InstanceFields);
        if (inlineArray is not null)
        {
            var (elementSize, elementAlign) = ComputeLayout(fields[0].FieldType);
            var align = Math.Max(elementAlign, explicitAlign);
            return (AlignUp(elementSize * inlineArray.Length, align), align);
        }

        if (fields.Length == 0)
        {
            var byteSize = Unsafe.SizeOf<byte>();
            var align = explicitAlign > 0 ? explicitAlign : byteSize;
            return (AlignUp(byteSize, align), align);
        }

        return type.IsExplicitLayout
            ? ComputeExplicitLayout(fields, explicitAlign)
            : ComputeSequentialLayout(type, fields, explicitAlign);
    }

    private static (int Size, int Alignment) ComputeSequentialLayout(Type type, FieldInfo[] fields, int explicitAlign)
    {
        var byteSize = Unsafe.SizeOf<byte>();
        var pack = type.StructLayoutAttribute?.Pack ?? 0;
        var offset = 0;
        var minEmptySize = 0;
        var maxAlign = explicitAlign > 0 ? explicitAlign : byteSize;
        var emptyOffsets = new Dictionary<Type, HashSet<int>>();
        foreach (var field in fields)
        {
            var (fieldSize, fieldAlign) = ComputeLayout(field.FieldType);
            if (pack > 0)
            {
                fieldAlign = Math.Min(fieldAlign, pack);
            }

            maxAlign = Math.Max(maxAlign, fieldAlign);
            if (IsNoUniqueEmpty(field))
            {
                var place = ReserveEmptyOffset(field.FieldType, fieldAlign, emptyOffsets);
                minEmptySize = Math.Max(minEmptySize, place + byteSize);
                continue;
            }

            offset = AlignUp(offset, fieldAlign) + fieldSize;
        }

        var rawSize = Math.Max(offset, minEmptySize);
        if (rawSize == 0)
        {
            rawSize = byteSize;
        }

        return (AlignUp(rawSize, maxAlign), maxAlign);
    }

    private static (int Size, int Alignment) ComputeExplicitLayout(FieldInfo[] fields, int explicitAlign)
    {
        var byteSize = Unsafe.SizeOf<byte>();
        var maxEnd = 0;
        var maxAlign = explicitAlign > 0 ? explicitAlign : byteSize;
        foreach (var field in fields)
        {
            var (fieldSize, fieldAlign) = ComputeLayout(field.FieldType);
            maxAlign = Math.Max(maxAlign, fieldAlign);
            var fieldOffset = field.GetCustomAttribute<FieldOffsetAttribute>(inherit: false)?.Value ?? 0;
            if (!IsNoUniqueEmpty(field))
            {
                maxEnd = Math.Max(maxEnd, fieldOffset + fieldSize);
            }
        }

        var rawSize = maxEnd == 0 ? byteSize : maxEnd;
        return (AlignUp(rawSize, maxAlign), maxAlign);
    }

    private static int ReserveEmptyOffset(Type fieldType, int fieldAlign, Dictionary<Type, HashSet<int>> emptyOffsets)
    {
        if (!emptyOffsets.TryGetValue(fieldType, out var used))
        {
            used = [];
            emptyOffsets.Add(fieldType, used);
        }

        var place = 0;
        while (!used.Add(place))
        {
            place += fieldAlign;
        }

        return place;
    }

    private static bool ContainsCudaLayoutAttribute(Type type)
    {
        if (type.IsPrimitive || type.IsEnum || type.IsPointer)
        {
            return false;
        }

        if (type.IsDefined(typeof(CudaAlignAttribute), inherit: false))
        {
            return true;
        }

        foreach (var field in type.GetFields(InstanceFields))
        {
            if (field.IsDefined(typeof(CudaNoUniqueAddressAttribute), inherit: false)
                || ContainsCudaLayoutAttribute(field.FieldType))
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsNoUniqueEmpty(FieldInfo field) =>
        field.IsDefined(typeof(CudaNoUniqueAddressAttribute), inherit: false) && IsEmptyStruct(field.FieldType);

    private static bool IsEmptyStruct(Type type) =>
        type is { IsValueType: true, IsPrimitive: false, IsEnum: false, IsPointer: false }
        && type.GetFields(InstanceFields).All(field => IsEmptyStruct(field.FieldType));

    private static bool IsAlignmentHelper(FieldInfo field) =>
        field.FieldType.IsGenericType && field.FieldType.GetGenericTypeDefinition() == typeof(Alignment<>);

    private static bool IsStandardLayoutCore(Type type)
    {
        if (type.IsPrimitive || type.IsEnum || type.IsPointer)
        {
            return true;
        }

        var fields = type.GetFields(InstanceFields).Where(field => !IsAlignmentHelper(field)).ToArray();
        if (fields.Length == 0)
        {
            return true;
        }

        var access = fields[0].Attributes & FieldAttributes.FieldAccessMask;
        foreach (var field in fields)
        {
            if ((field.Attributes & FieldAttributes.FieldAccessMask) != access || !IsStandardLayoutCore(field.FieldType))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsLayoutCompatibleCore(Type first, Type second)
    {
        if (first == second)
        {
            return true;
        }

        if (first.IsPrimitive || second.IsPrimitive || first.IsPointer || second.IsPointer)
        {
            return false;
        }

        if (first.IsEnum || second.IsEnum)
        {
            return first.IsEnum && second.IsEnum && Enum.GetUnderlyingType(first) == Enum.GetUnderlyingType(second);
        }

        if (!IsStandardLayoutCore(first) || !IsStandardLayoutCore(second) || ComputeLayout(first) != ComputeLayout(second))
        {
            return false;
        }

        var firstFields = first.GetFields(InstanceFields).Where(field => !IsAlignmentHelper(field)).ToArray();
        var secondFields = second.GetFields(InstanceFields).Where(field => !IsAlignmentHelper(field)).ToArray();
        if (firstFields.Length != secondFields.Length || first.IsExplicitLayout != second.IsExplicitLayout)
        {
            return false;
        }

        for (var i = 0; i < firstFields.Length; i++)
        {
            if (!IsLayoutCompatibleCore(firstFields[i].FieldType, secondFields[i].FieldType))
            {
                return false;
            }

            if (first.IsExplicitLayout
                && firstFields[i].GetCustomAttribute<FieldOffsetAttribute>(inherit: false)?.Value
                    != secondFields[i].GetCustomAttribute<FieldOffsetAttribute>(inherit: false)?.Value)
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryMeasureLeafLayout(Type type, out (int Size, int Alignment) layout)
    {
        if (type.IsEnum)
        {
            return TryMeasureLeafLayout(Enum.GetUnderlyingType(type), out layout);
        }

        if (type.IsPointer)
        {
            layout = MeasureRuntimeLayoutCore<nint>();
            return true;
        }

        if (type.IsGenericType)
        {
            var definition = type.GetGenericTypeDefinition();
            if (definition == typeof(Vector64<>))
            {
                layout = MeasureRuntimeLayoutCore<Vector64<byte>>();
                return true;
            }

            if (definition == typeof(Vector128<>))
            {
                layout = MeasureRuntimeLayoutCore<Vector128<byte>>();
                return true;
            }

            if (definition == typeof(Vector256<>))
            {
                layout = MeasureRuntimeLayoutCore<Vector256<byte>>();
                return true;
            }

            if (definition == typeof(Vector512<>))
            {
                layout = MeasureRuntimeLayoutCore<Vector512<byte>>();
                return true;
            }
        }

        return TryMeasureScalarLayout(type, out layout);
    }

    private static bool TryMeasureScalarLayout(Type type, out (int Size, int Alignment) layout)
    {
        if (type == typeof(bool))
        {
            layout = MeasureRuntimeLayoutCore<bool>();
        }
        else if (type == typeof(byte))
        {
            layout = MeasureRuntimeLayoutCore<byte>();
        }
        else if (type == typeof(sbyte))
        {
            layout = MeasureRuntimeLayoutCore<sbyte>();
        }
        else if (type == typeof(char))
        {
            layout = MeasureRuntimeLayoutCore<char>();
        }
        else if (type == typeof(short))
        {
            layout = MeasureRuntimeLayoutCore<short>();
        }
        else if (type == typeof(ushort))
        {
            layout = MeasureRuntimeLayoutCore<ushort>();
        }
        else if (type == typeof(int))
        {
            layout = MeasureRuntimeLayoutCore<int>();
        }
        else if (type == typeof(uint))
        {
            layout = MeasureRuntimeLayoutCore<uint>();
        }
        else if (type == typeof(float))
        {
            layout = MeasureRuntimeLayoutCore<float>();
        }
        else if (type == typeof(long))
        {
            layout = MeasureRuntimeLayoutCore<long>();
        }
        else if (type == typeof(ulong))
        {
            layout = MeasureRuntimeLayoutCore<ulong>();
        }
        else if (type == typeof(double))
        {
            layout = MeasureRuntimeLayoutCore<double>();
        }
        else
        {
            return TryMeasureExtendedScalarLayout(type, out layout);
        }

        return true;
    }

    private static bool TryMeasureExtendedScalarLayout(Type type, out (int Size, int Alignment) layout)
    {
        if (type == typeof(nint))
        {
            layout = MeasureRuntimeLayoutCore<nint>();
        }
        else if (type == typeof(nuint))
        {
            layout = MeasureRuntimeLayoutCore<nuint>();
        }
        else if (type == typeof(Half))
        {
            layout = MeasureRuntimeLayoutCore<Half>();
        }
        else if (type == typeof(Int128))
        {
            layout = MeasureRuntimeLayoutCore<Int128>();
        }
        else if (type == typeof(UInt128))
        {
            layout = MeasureRuntimeLayoutCore<UInt128>();
        }
        else if (type == typeof(decimal))
        {
            layout = MeasureRuntimeLayoutCore<decimal>();
        }
        else if (type == typeof(CLong))
        {
            layout = MeasureRuntimeLayoutCore<CLong>();
        }
        else if (type == typeof(CULong))
        {
            layout = MeasureRuntimeLayoutCore<CULong>();
        }
        else
        {
            layout = default;
            return false;
        }

        return true;
    }

    private static (int Size, int Alignment) MeasureRuntimeLayoutCore<T>()
        where T : unmanaged
    {
        var size = Unsafe.SizeOf<T>();
        return (size, Unsafe.SizeOf<AfterByte<T>>() - size);
    }

    private static int AlignUp(int value, int alignment) =>
        alignment <= Unsafe.SizeOf<byte>() ? value : (value + alignment - 1) / alignment * alignment;

    [StructLayout(LayoutKind.Sequential)]
    private struct AfterByte<T>
        where T : unmanaged
    {
        public byte First;
        public T Value;
    }
}
